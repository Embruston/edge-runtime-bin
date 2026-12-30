#include <jni.h>
#include <android/log.h>
#include "llama.h"

#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#define LOG_TAG "EdgeLlamaJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

namespace {

std::mutex g_mutex;
bool g_backend_inited = false;
llama_model * g_model = nullptr;
llama_context * g_ctx = nullptr;
std::string g_model_path;
int32_t g_n_ctx = 2048;
int32_t g_n_threads = 4;
std::atomic<bool> g_stop{false};

void free_model_locked() {
    if (g_ctx != nullptr) { llama_free(g_ctx); g_ctx = nullptr; }
    if (g_model != nullptr) { llama_model_free(g_model); g_model = nullptr; }
    g_model_path.clear();
}

std::string build_prompt(
    const llama_model * model,
    const std::vector<std::string> & roles,
    const std::vector<std::string> & contents,
    bool enable_thinking
) {
    const char * tmpl = llama_model_chat_template(model, nullptr);
    bool is_chatml = (tmpl != nullptr && std::strstr(tmpl, "<|im_start|>") != nullptr);

    if (!is_chatml && tmpl != nullptr) {
        std::vector<llama_chat_message> msgs;
        msgs.reserve(roles.size());
        for (size_t i = 0; i < roles.size(); ++i) {
            msgs.push_back({roles[i].c_str(), contents[i].c_str()});
        }
        int32_t needed = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), true, nullptr, 0);
        if (needed > 0) {
            std::string out(needed + 1, '\0');
            int32_t written = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), true, out.data(), (int32_t)out.size());
            if (written > 0) {
                out.resize(written);
                return out;
            }
        }
    }

    std::string out;
    out.reserve(2048);
    for (size_t i = 0; i < roles.size(); ++i) {
        out += "<|im_start|>";
        out += roles[i];
        out += "\n";
        out += contents[i];
        out += "<|im_end|>\n";
    }
    out += "<|im_start|>assistant\n";
    if (!enable_thinking && tmpl != nullptr && std::strstr(tmpl, "enable_thinking") != nullptr) {
        out += "<think>\n\n</think>\n";
    }
    return out;
}

} // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_com_quai_app_LlamaCppEngine_nativeLoadModel(
    JNIEnv * env, jobject, jstring jPath, jint nCtx, jint nThreads
) {
    const char * cPath = env->GetStringUTFChars(jPath, nullptr);
    std::string path(cPath ? cPath : "");
    env->ReleaseStringUTFChars(jPath, cPath);

    std::lock_guard<std::mutex> lock(g_mutex);
    g_stop.store(false);

    if (!g_backend_inited) {
        llama_backend_init();
        g_backend_inited = true;
    }
    if (g_model != nullptr && g_ctx != nullptr && g_model_path == path && g_n_ctx == nCtx) {
        return env->NewStringUTF("OK");
    }

    free_model_locked();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    llama_model * model = llama_model_load_from_file(path.c_str(), mparams);
    if (!model) {
        return env->NewStringUTF("ERR:Could not load GGUF model file (check free RAM).");
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t)nCtx;
    cparams.n_batch = 512;
    cparams.n_ubatch = 256;
    cparams.n_threads = nThreads;
    cparams.n_threads_batch = nThreads;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        llama_model_free(model);
        return env->NewStringUTF("ERR:Could not allocate context (try 2048 Max Context Tokens).");
    }

    g_model = model;
    g_ctx = ctx;
    g_model_path = path;
    g_n_ctx = nCtx;
    g_n_threads = nThreads;
    LOGI("Text GGUF ready (ctx=%d, threads=%d)", g_n_ctx, g_n_threads);
    return env->NewStringUTF("OK");
}

JNIEXPORT void JNICALL
Java_com_quai_app_LlamaCppEngine_nativeUnloadModel(JNIEnv *, jobject) {
    g_stop.store(true);
    std::lock_guard<std::mutex> lock(g_mutex);
    free_model_locked();
}

JNIEXPORT void JNICALL
Java_com_quai_app_LlamaCppEngine_nativeCancel(JNIEnv *, jobject) {
    g_stop.store(true);
}

JNIEXPORT jstring JNICALL
Java_com_quai_app_LlamaCppEngine_nativeGenerate(
    JNIEnv * env,
    jobject,
    jobjectArray jRoles,
    jobjectArray jContents,
    jboolean jEnableThinking,
    jint jMaxOutTokens,
    jfloat jTemp,
    jfloat jTopP,
    jint jTopK,
    jobject jCallback
) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_stop.store(false);

    if (!g_model || !g_ctx) {
        return env->NewStringUTF("ERR:Model is not loaded.");
    }

    jsize msgCount = env->GetArrayLength(jRoles);
    std::vector<std::string> roles;
    std::vector<std::string> contents;
    roles.reserve(msgCount);
    contents.reserve(msgCount);

    for (jsize i = 0; i < msgCount; ++i) {
        auto jr = (jstring)env->GetObjectArrayElement(jRoles, i);
        auto jc = (jstring)env->GetObjectArrayElement(jContents, i);
        const char * cr = jr ? env->GetStringUTFChars(jr, nullptr) : "";
        const char * cc = jc ? env->GetStringUTFChars(jc, nullptr) : "";
        roles.emplace_back(cr ? cr : "");
        contents.emplace_back(cc ? cc : "");
        if (jr) { env->ReleaseStringUTFChars(jr, cr); env->DeleteLocalRef(jr); }
        if (jc) { env->ReleaseStringUTFChars(jc, cc); env->DeleteLocalRef(jc); }
    }

    jclass cbCls = env->GetObjectClass(jCallback);
    jmethodID mOnTokenBytes = env->GetMethodID(cbCls, "onTokenBytes", "([B)V");

    std::string prompt = build_prompt(g_model, roles, contents, jEnableThinking == JNI_TRUE);
    llama_memory_clear(llama_get_memory(g_ctx), true);

    const llama_vocab * vocab = llama_model_get_vocab(g_model);
    int32_t nMax = (int32_t)prompt.size() + 64;
    std::vector<llama_token> tokens(nMax);
    int32_t nTok = llama_tokenize(vocab, prompt.c_str(), (int32_t)prompt.size(), tokens.data(), nMax, true, true);
    if (nTok < 0) {
        tokens.resize(-nTok);
        nTok = llama_tokenize(vocab, prompt.c_str(), (int32_t)prompt.size(), tokens.data(), (int32_t)tokens.size(), true, true);
    }
    if (nTok <= 0) return env->NewStringUTF("ERR:Prompt tokenization failed.");
    tokens.resize(nTok);
    if (nTok >= g_n_ctx - 64) return env->NewStringUTF("ERR:Prompt exceeds Max Context Tokens.");

    const int32_t batchSize = 512;
    for (int32_t i = 0; i < nTok; i += batchSize) {
        if (g_stop.load()) return env->NewStringUTF("STOPPED");
        int32_t cnt = (i + batchSize < nTok) ? batchSize : (nTok - i);
        if (llama_decode(g_ctx, llama_batch_get_one(tokens.data() + i, cnt)) != 0) {
            return env->NewStringUTF("ERR:Prompt decode failed.");
        }
    }

    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(
        smpl,
        llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), 64, 1.05f, 0.0f, 0.0f)
    );
    if (jTemp <= 0.02f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(smpl, llama_sampler_init_top_k(jTopK));
        llama_sampler_chain_add(smpl, llama_sampler_init_top_p(jTopP, 1));
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(jTemp));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }

    int32_t avail = g_n_ctx - nTok - 8;
    if (avail < 64) avail = 64;
    int32_t maxGen = (jMaxOutTokens > avail) ? avail : jMaxOutTokens;

    char pieceBuf[256];
    int32_t generated = 0;

    for (int32_t step = 0; step < maxGen; ++step) {
        if (g_stop.load()) break;
        llama_token id = llama_sampler_sample(smpl, g_ctx, -1);
        if (llama_vocab_is_eog(vocab, id)) break;

        int32_t n = llama_token_to_piece(vocab, id, pieceBuf, sizeof(pieceBuf), 0, true);
        if (n > 0 && mOnTokenBytes) {
            if (n > (int32_t)sizeof(pieceBuf)) n = (int32_t)sizeof(pieceBuf);
            jbyteArray arr = env->NewByteArray(n);
            env->SetByteArrayRegion(arr, 0, n, reinterpret_cast<const jbyte *>(pieceBuf));
            env->CallVoidMethod(jCallback, mOnTokenBytes, arr);
            env->DeleteLocalRef(arr);
        }
        generated++;

        if (llama_decode(g_ctx, llama_batch_get_one(&id, 1)) != 0) break;
    }

    llama_sampler_free(smpl);
    std::string okMsg = "OK:" + std::to_string(nTok) + ":" + std::to_string(generated);
    return env->NewStringUTF(okMsg.c_str());
}

} // extern "C"

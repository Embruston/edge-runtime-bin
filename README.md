# edge-runtime-bin

Precompiled open-source `arm64-v8a` runtime binaries and checksum manifest metadata for on-demand local text inference.

## Contents
- `manifest.json` — current release version, ABI, download URL, byte size, and SHA-256 checksum.
- GitHub Releases — stripped `libllama_edge_arm64.so` built directly from upstream [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (MIT License) with a minimal text-only JNI wrapper (`cpp/llama_jni.cpp`).

## Build Profile
- Target ABI: `arm64-v8a` (`armv8.2-a+dotprod+fp16`, Android API 31+, 16 KB page aligned)
- Mode: Text-only CPU inference (`MinSizeRel`, stripped, static C++ runtime)
- Integrity: Always verify the downloaded file's SHA-256 against `manifest.json` before loading.

## License
- Upstream `llama.cpp` is licensed under the MIT License.

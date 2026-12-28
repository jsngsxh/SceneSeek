#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
root=".runtime/android-qwen"
archive="$root/llama-b12898-bin-android-arm64.tar.gz"
digest="4a24ef98511fe764427e78a84e610450f11063796bc36db851093dfcf9fd225a"
url="https://github.com/ggml-org/llama.cpp/releases/download/b12898/${archive##*/}"
release="$root/release"
stage="$root/probe"

mkdir -p "$root" "$release" "$stage/libs/arm64-v8a" "$stage/assets"
if [[ ! -f "$archive" ]] || ! printf '%s  %s\n' "$digest" "$archive" | sha256sum --check --status; then
    curl --fail --location --retry 2 --connect-timeout 20 "$url" -o "$archive.part"
    printf '%s  %s\n' "$digest" "$archive.part" | sha256sum --check
    mv "$archive.part" "$archive"
fi
tar -xzf "$archive" -C "$release" --wildcards \
    'llama-b12898/libggml-base.so' 'llama-b12898/libggml.so' \
    'llama-b12898/libggml-cpu-android*.so' 'llama-b12898/libllama.so' \
    'llama-b12898/libllama-common.so' 'llama-b12898/libmtmd.so' \
    'llama-b12898/llama-mtmd-cli' 'llama-b12898/LICENSE'
for library in "$release"/llama-b12898/libggml-cpu-android*.so; do
    install -m 755 "$library" "$stage/libs/arm64-v8a/"
done
for name in libggml.so libggml-base.so libllama.so libllama-common.so libmtmd.so; do
    install -m 755 "$release/llama-b12898/$name" "$stage/libs/arm64-v8a/"
done
# Android installs packaged native entries into its executable, read-only native library directory.
install -m 755 "$release/llama-b12898/llama-mtmd-cli" "$stage/libs/arm64-v8a/libsceneseek_qwen_probe.so"
install -m 644 "$release/llama-b12898/LICENSE" "$stage/assets/llama.cpp-LICENSE.txt"

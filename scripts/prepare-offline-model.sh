#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
directory=".runtime/offline/model"
model="$directory/embeddinggemma-2-text-vision-440m.litertlm"
digest="92dcbea108899e5d6e30d919b0744f90d9967e80c67a4ab5503ac16d54f62eb0"
revision="538e6574db281b4fe17993a3212f10c73bd678c6"
url="https://huggingface.co/litert-community/embeddinggemma-2-text-vision-440m-litert-lm/resolve/$revision/embeddinggemma-2-text-vision-440m.litertlm"

mkdir -p "$directory"
if [[ -s "$model" ]] && printf '%s  %s\n' "$digest" "$model" | sha256sum --check --status; then
    cp third_party/EmbeddingGemma-APACHE-2.0.txt "$directory/embeddinggemma-apache-2.0.txt"
    exit 0
fi
temporary=$(mktemp "$directory/model.XXXXXX")
trap 'unlink "$temporary" 2>/dev/null || true' EXIT
curl --fail --location --retry 2 "$url?download=true" --output "$temporary"
printf '%s  %s\n' "$digest" "$temporary" | sha256sum --check
mv "$temporary" "$model"
cp third_party/EmbeddingGemma-APACHE-2.0.txt "$directory/embeddinggemma-apache-2.0.txt"

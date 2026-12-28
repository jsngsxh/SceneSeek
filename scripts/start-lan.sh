#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
workspace=$PWD
runtime="$workspace/.runtime"
python="$workspace/.venv/bin/python"
model_server="$runtime/llama/llama-b12898/llama-server"
blobs="${OLLAMA_MODELS:-$HOME/.ollama/models}/blobs"
model="$blobs/sha256-3a859c4dca6883593e389a08987f04762f2a374d475cabc1538360473a72b1da"
projector="$blobs/sha256-70ac570fd36b65a64fbb99883c34d5196368c1cf8f63d8402802a34a0ed2b363"
host="${1:-$(ip -4 route get 1.1.1.1 | awk '{for(i=1;i<=NF;i++) if($i=="src"){print $(i+1); exit}}')}"
device="${SCENESEEK_VULKAN_DEVICE:-Vulkan0}"

if [[ ! -x "$python" || ! -x "$model_server" || ! -s "$model" || ! -s "$projector" ]]; then
    printf '%s\n' '本机 Python 环境、llama.cpp 或模型文件缺失，请按 README 准备。' >&2
    exit 1
fi
if [[ ! "$host" =~ ^(10\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[01])\.|127\.)[0-9.]+$ ]]; then
    printf '%s\n' '请使用电脑在局域网中的 IPv4 地址。' >&2
    exit 1
fi

endpoint="http://$host:8766"
if systemctl --user is-active --quiet sceneseek-lan.service; then
    previous=$(cat "$runtime/lan-url" 2>/dev/null || true)
    if [[ "$previous" != "$endpoint" ]]; then
        printf '%s\n' '局域网地址已变化。请先停止原有 sceneseek-lan.service 后重新运行。' >&2
        exit 1
    fi
fi

"$python" - "$runtime/lan-token" <<'PY'
import os
from pathlib import Path
import secrets
import sys

token = Path(sys.argv[1])
if not token.exists():
    with os.fdopen(os.open(token, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as output:
        output.write(secrets.token_hex(8).upper() + "\n")
PY

if ! systemctl --user is-active --quiet sceneseek-model.service; then
    systemd-run --user --unit=sceneseek-model --collect --working-directory="$workspace" -- \
        "$model_server" --model "$model" --mmproj "$projector" --alias qwen3-vl:4b-instruct \
        --host 127.0.0.1 --port 11435 --ctx-size 8192 --parallel 1 --cache-ram 0 \
        --device "$device" --n-gpu-layers 999
fi
if ! systemctl --user is-active --quiet sceneseek-lan.service; then
    systemd-run --user --unit=sceneseek-lan --collect --working-directory="$workspace" -- \
        "$python" -m sceneseek.serve --host "$host" --token-file "$runtime/lan-token"
fi
printf '%s\n' "$endpoint" > "$runtime/lan-url"
printf '电脑地址 %s\n配对码 %s\n' "$endpoint" "$(cat "$runtime/lan-token")"

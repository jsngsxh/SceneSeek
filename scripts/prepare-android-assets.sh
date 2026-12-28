#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
apk="${1:-.runtime/SceneSeek-0.3.7-Offline.apk}"
expected="37f6ca4f87455fbdbd8ee6b3e6696b60e28b3071ed8cde2586eee69b388e767b"
if [[ ! -f "$apk" ]]; then
  mkdir -p "$(dirname "$apk")"
  curl --fail --location --retry 2 "https://github.com/jsngsxh/SceneSeek/releases/download/v0.3.7/SceneSeek-0.3.7-Offline.apk" -o "$apk.part"
  mv "$apk.part" "$apk"
fi
printf '%s  %s\n' "$expected" "$apk" | sha256sum --check
python3 - "$apk" <<'PY'
from pathlib import Path
from zipfile import ZipFile
import shutil,sys
root=Path(".runtime")
with ZipFile(sys.argv[1]) as z:
    mapping={
      "assets/embeddinggemma-2-text-vision-440m.litertlm":root/"offline/model/embeddinggemma-2-text-vision-440m.litertlm",
      "assets/embeddinggemma-apache-2.0.txt":root/"offline/model/embeddinggemma-apache-2.0.txt",
      "assets/efficientdet-lite0.tflite":root/"quality-review/models/efficientdet-lite0.tflite",
      "assets/pose-landmarker-lite.task":root/"quality-review/models/pose-landmarker-lite.task",
      "assets/llama.cpp-LICENSE.txt":root/"android-qwen/probe/assets/llama.cpp-LICENSE.txt",
    }
    for name in z.namelist():
        part=Path(name).name
        if name.startswith("lib/arm64-v8a/") and part.startswith(("libsceneseek_qwen","libggml","libllama","libmtmd")):
            mapping[name]=root/"android-qwen/probe/libs/arm64-v8a"/part
    for name,target in mapping.items():
        target.parent.mkdir(parents=True,exist_ok=True)
        with z.open(name) as src,target.open("wb") as out:shutil.copyfileobj(src,out)
print("SceneSeek assets are ready.")
PY

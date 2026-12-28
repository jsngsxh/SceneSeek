import argparse
import json
from pathlib import Path
import sys

import av

from .search import AnalysisError, DEFAULT_MODEL, DEFAULT_PORT, find_clips
from .scene_presence import find_visible_scenes


def main() -> int:
    parser = argparse.ArgumentParser(description="用一句中文在原片中搜索视频片段")
    parser.add_argument("video", type=Path, help="本地视频路径")
    parser.add_argument("query", help="一句自然语言查询")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="本机 llama.cpp 端口")
    parser.add_argument("--sample-ms", type=int, help="抽帧间隔，单位毫秒")
    parser.add_argument("--coarse-only", action="store_true", help="只运行初筛，用于效果对照")
    parser.add_argument("--scene-presence", action="store_true", help="对照实验：逐帧检索可见物体或场景")
    arguments = parser.parse_args()
    query = arguments.query.strip()
    interval_ms = arguments.sample_ms
    if interval_ms is None:
        interval_ms = 2500 if arguments.scene_presence else 1000
    if not query or interval_ms < 100 or not 1 <= arguments.port <= 65535:
        parser.error("请提供查询、至少 100 毫秒的抽帧间隔和有效的端口")
    try:
        search = find_visible_scenes if arguments.scene_presence else find_clips
        result = search(
            arguments.video, query, model=arguments.model,
            port=arguments.port, interval_ms=interval_ms, verify=not arguments.coarse_only,
        )
    except (AnalysisError, av.FFmpegError, OSError, ValueError) as error:
        print(
            json.dumps({"status": "analysis_failed", "error": str(error)}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

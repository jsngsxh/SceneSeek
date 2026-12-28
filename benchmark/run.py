"""Measure confirmed clips against manually checked source-time intervals."""

import argparse
import json
from pathlib import Path
import sys

import av

from sceneseek.search import AnalysisError, DEFAULT_MODEL, DEFAULT_PORT, find_clips, temporal_iou


def score(expected: list[list[int]], clips: list[dict]) -> dict:
    confirmed = [clip for clip in clips if not clip["needs_review"]]
    pairs = []
    for index, clip in enumerate(confirmed):
        for truth_index, (start, end) in enumerate(expected):
            iou = temporal_iou(clip["start_ms"], clip["end_ms"], start, end)
            if iou >= 0.5:
                pairs.append((iou, index, truth_index))

    paired_clips = set()
    paired_truth = set()
    matches = []
    for iou, index, truth_index in sorted(pairs, reverse=True):
        if index in paired_clips or truth_index in paired_truth:
            continue
        paired_clips.add(index)
        paired_truth.add(truth_index)
        clip = confirmed[index]
        start, end = expected[truth_index]
        matches.append({
            "clip_id": clip["clip_id"],
            "expected_index": truth_index,
            "iou": round(iou, 3),
            "start_error_ms": clip["start_ms"] - start,
            "end_error_ms": clip["end_ms"] - end,
        })

    return {
        "correct": len(matches),
        "missed": len(expected) - len(matches),
        "false_positives": len(confirmed) - len(matches),
        "needs_review": len(clips) - len(confirmed),
        "matches": matches,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--sample-ms", type=int, default=1000)
    parser.add_argument("--coarse-only", action="store_true", help="只运行初筛，用于效果对照")
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("cases.json"))
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.sample_ms < 100 or not 1 <= arguments.port <= 65535:
        parser.error("请提供至少 100 毫秒的抽帧间隔和有效的端口")

    rows = []
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    cases = json.loads(arguments.cases.read_text(encoding="utf-8"))
    for case in cases:
        try:
            result = find_clips(
                arguments.cases.parent / case["video"],
                case["query"],
                model=arguments.model,
                port=arguments.port,
                interval_ms=arguments.sample_ms,
                verify=not arguments.coarse_only,
            )
            row = {**case, **result, **score(case["expected_ms"], result["clips"])}
        except (AnalysisError, av.FFmpegError, OSError, ValueError) as error:
            row = {**case, "status": "analysis_failed", "error": str(error)}
        rows.append(row)
        print(f'{row["id"]} · {row["status"]}', file=sys.stderr, flush=True)
        arguments.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return int(any(row["status"] == "analysis_failed" for row in rows))


if __name__ == "__main__":
    sys.exit(main())

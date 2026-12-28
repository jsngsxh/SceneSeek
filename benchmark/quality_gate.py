"""Evaluate an engine result JSON per case against manually inspected video intervals."""

import argparse
import json
from pathlib import Path


def overlap(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def evaluate(case, result):
    if result.get("status") not in {"matches_found", "no_match", "needs_review"}:
        return {"passed": False, "failures": ["分析未完成或结果状态无法识别"]}
    errors = []
    clips = []
    confirmed = []
    for item in result["clips"]:
        start, end = item["start_ms"], item["end_ms"]
        if not all(type(time) is int for time in (start, end)) or not 0 <= start < end <= case["duration_ms"] + 150:
            errors.append(f"时间无效 {start}–{end} ms")
            continue
        clips.append((start, end))
        if not item.get("needs_review", False):
            confirmed.append((start, end))
    if clips != sorted(clips) or any(left[1] > right[0] for left, right in zip(clips, clips[1:])):
        errors.append("结果未按原片时间排序或相互重叠")
    if "expected_clip_count" in case and len(clips) != case["expected_clip_count"]:
        errors.append(f"应返回 {case['expected_clip_count']} 段，实际 {len(clips)} 段")
    if "max_clip_ms" in case:
        for start, end in clips:
            if end - start > case["max_clip_ms"]:
                errors.append(f"区间过长 {start}–{end} ms")
    for event in case.get("events", []):
        time = event["time_ms"]
        matches = [clip for clip in confirmed if clip[0] <= time < clip[1]]
        if len(matches) != 1:
            errors.append(f"{event['label']}需要一段已确认片段，实际 {len(matches)} 段")
    positive_metrics = []
    for target in case.get("positive_spans", []):
        span = (target["start_ms"], target["end_ms"])
        covered = 0
        cursor = span[0]
        for start, end in sorted(confirmed):
            left, right = max(cursor, start), min(span[1], end)
            if right > left:
                covered += right - left
                cursor = right
        coverage = covered / (span[1] - span[0])
        metric = {"label": target["label"], "coverage": round(coverage, 3)}
        positive_metrics.append(metric)
        if coverage < target["min_coverage"]:
            errors.append(f"{target['label']}覆盖率 {coverage:.1%}")
        if "max_edge_error_ms" in target and confirmed:
            closest = max(confirmed, key=lambda clip: overlap(span, clip))
            start_error, end_error = closest[0] - span[0], closest[1] - span[1]
            metric.update(start_error_ms=start_error, end_error_ms=end_error)
            if max(abs(start_error), abs(end_error)) > target["max_edge_error_ms"]:
                errors.append(f"{target['label']}边界偏差 {start_error:+d}/{end_error:+d} ms")
    for negative in case.get("negative_spans", []):
        span = (negative["start_ms"], negative["end_ms"])
        if any(overlap(span, clip) > 250 for clip in clips):
            errors.append(f"误返回「{negative['label']}」")
    return {"passed": not errors, "failures": errors, "clips": len(clips), "positive_spans": positive_metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="结果目录，其中每个用例对应 <id>.json")
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("quality_cases.json"))
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    report = {}
    for case in cases:
        filename = args.results / f"{case['id']}.json"
        try:
            result = json.loads(filename.read_text(encoding="utf-8"))
            report[case["id"]] = evaluate(case, result)
        except (OSError, ValueError, TypeError, KeyError) as error:
            report[case["id"]] = {"passed": False, "failures": [f"缺少有效结果 {error}"]}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if all(item["passed"] for item in report.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

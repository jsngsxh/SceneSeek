"""Run the Android candidate locator against fully reviewed Chinese search queries."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np

from benchmark.run import score
from benchmark.temporal_features import INTERVAL_MS, load_manifest, query_cache_key
from benchmark.train_temporal import android_candidates, build_baseline, read_case, summarize


def ranked_by_peak(clips: list[dict], times: np.ndarray, similarity: np.ndarray) -> list[dict]:
    def peak(clip: dict) -> float:
        mask = (times >= clip["start_ms"]) & (times < clip["end_ms"])
        return float(similarity[mask].max()) if mask.any() else float("-inf")

    return sorted(clips, key=lambda clip: (-peak(clip), clip["start_ms"]))


def greatest_overlap(start: int, end: int, clips: list[dict]) -> int:
    return max((max(0, min(end, clip["end_ms"]) - max(start, clip["start_ms"]))
                for clip in clips), default=0)


def audit_case(case, classes: Path, evidence: Path | None = None) -> dict:
    metadata = case.metadata
    expected = metadata["expected_ms"]
    negatives = metadata.get("background_ms", [])
    if metadata.get("annotation_complete") is not True:
        raise ValueError(f"验收批次需要覆盖全片：{metadata['id']}")
    for spans in (expected, negatives):
        if any(end > case.duration_ms for _, end in spans):
            raise ValueError(f"区间超过原片时长：{metadata['id']}")
    if any(max(start, bad_start) < min(end, bad_end)
           for start, end in expected for bad_start, bad_end in negatives):
        raise ValueError(f"相似负例与匹配区间重叠：{metadata['id']}")

    clips = ranked_by_peak(android_candidates(case, classes, evidence), case.times, case.similarity)
    confirmed = [clip for clip in clips if not clip["needs_review"]]
    include_review = [{**clip, "needs_review": False} for clip in clips]
    coverage = [greatest_overlap(start, end, clips) / (end - start) for start, end in expected]
    peak_time = int(case.times[np.argmax(case.similarity)]) if len(case.times) else -1
    return {
        "id": metadata["id"], "category": metadata["category"], "query": metadata["query"],
        "source": case.group, "expected_ms": expected, "background_ms": negatives, "candidates": clips,
        "sampled_events": sum(bool(((case.times >= start) & (case.times < end)).any()) for start, end in expected),
        "raw_peak_in_reference": any(start <= peak_time < end for start, end in expected),
        "events_touched_by_a_candidate": sum(fraction > 0 for fraction in coverage),
        "events_half_covered_by_a_candidate": sum(fraction >= 0.5 for fraction in coverage),
        "hard_negative_returned": sum(
            greatest_overlap(start, end, confirmed) >= (end - start) / 2 for start, end in negatives),
        "top1": score(expected, include_review[:1]), "top3": score(expected, include_review[:3]),
        "all_candidates": score(expected, include_review), "confirmed": score(expected, clips),
    }


def summary(rows: list[dict]) -> dict:
    positive = [row for row in rows if row["expected_ms"]]
    solo = [row for row in positive if len(row["expected_ms"]) == 1]
    repeated = [row for row in positive if len(row["expected_ms"]) > 1]
    empty = [row for row in rows if not row["expected_ms"]]
    totals = {
        "videos": len({row["source"] for row in rows}), "queries": len(rows),
        "positive_queries": len(positive), "single_match_queries": len(solo), "multiple_match_queries": len(repeated),
        "no_match_queries": len(empty), "expected_events": sum(len(row["expected_ms"]) for row in positive),
        "sampled_events": sum(row["sampled_events"] for row in rows),
        "positive_queries_with_raw_peak_in_reference": sum(row["raw_peak_in_reference"] for row in positive),
        "events_touched_by_a_candidate": sum(row["events_touched_by_a_candidate"] for row in rows),
        "events_half_covered_by_a_candidate": sum(row["events_half_covered_by_a_candidate"] for row in rows),
        "hard_negative_windows": sum(len(row["background_ms"]) for row in rows),
        "hard_negative_windows_returned": sum(row["hard_negative_returned"] for row in rows),
        "no_match_queries_with_confirmed_clip": sum(row["confirmed"]["false_positives"] > 0 for row in empty),
        "no_match_queries_with_any_candidate": sum(bool(row["candidates"]) for row in empty),
    }
    for key in ("top1", "top3", "all_candidates", "confirmed"):
        counts = summarize([row[key] for row in rows])
        counts["positive_queries_with_hit"] = sum(row[key]["correct"] > 0 for row in positive)
        counts["multiple_match_queries_with_all_hits"] = sum(row[key]["missed"] == 0 for row in repeated)
        totals[key] = counts
    return totals


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_evidence(cache: Path, fine_cache: Path, case, target: Path) -> None:
    query_file = cache / f'query-{query_cache_key(case.metadata["query"])}.npz'
    with np.load(fine_cache / f'video-{case.metadata["source"]}.npz', allow_pickle=False) as fine, \
            np.load(query_file, allow_pickle=False) as query:
        times, vectors = fine["ms"], fine["frames"]
        interval = int(str(fine["signature"]).rsplit(":", 2)[1])
        if (interval >= INTERVAL_MS or int(fine["duration_ms"]) != case.duration_ms
                or not len(times) or np.any(np.diff(times) <= 0)):
            raise ValueError(f"精细复核缓存与粗搜时间线不一致：{case.metadata['id']}")
        scores = vectors @ query["embedding"]
    with target.open("wb") as stream:
        stream.write(struct.pack(">ii", *vectors.shape))
        times.astype(">i8").tofile(stream)
        scores.astype(">f4").tofile(stream)
        vectors.astype(">f4").tofile(stream)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--fine-cache", type=Path, help="细抽帧特征，用 Android 首尾复核回放替代中点边界")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--cases-output", type=Path)
    args = parser.parse_args()
    sources, cases = load_manifest(args.manifest)
    by_category = defaultdict(list)
    with TemporaryDirectory(prefix="sceneseek-acceptance-java-") as directory:
        classes = Path(directory)
        build_baseline(classes)
        for item in cases:
            case = read_case(args.cache, sources[item["source"]], item)
            evidence = None
            if args.fine_cache:
                evidence = classes / "boundary-evidence.bin"
                write_evidence(args.cache, args.fine_cache, case, evidence)
            by_category[item["category"]].append(audit_case(case, classes, evidence))
    rows = [row for group in by_category.values() for row in group]
    report = {
        "reference": "whole-video review of sampled images with approximate boundaries",
        "candidate_method": "Android OfflineTimeline at 1 s",
        "boundary_method": ("Android ClipBoundary replay with nearest cached frame"
                            if args.fine_cache else "sampling midpoints before the boundary pass"),
        "ranking": "peak EmbeddingGemma similarity inside each candidate; ties by start time",
        "iou_threshold": 0.5,
        "summary": summary(rows),
        "by_category": {category: summary(group) for category, group in by_category.items()},
    }
    write_json(args.report, report)
    if args.cases_output:
        write_json(args.cases_output, rows)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

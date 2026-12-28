"""Separate window evidence from interval proposal errors in a frozen CPU replay."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmark.compare_ranker_replay import load_case, result_row, write_evidence
from benchmark.evaluate_acceptance import ranked_by_peak
from benchmark.run import score
from benchmark.temporal_features import load_manifest
from benchmark.train_temporal import android_candidates, build_baseline
from benchmark.youku_corpus import save_json
from sceneseek.search import temporal_iou


def oracle_hits(expected, candidates):
    choices = [[index for index, clip in enumerate(candidates)
                if temporal_iou(start, end, clip["start_ms"], clip["end_ms"]) >= .5]
               for start, end in expected]
    assignment = {}

    def assign(event, visited):
        for clip in choices[event]:
            if clip in visited:
                continue
            visited.add(clip)
            if clip not in assignment or assign(assignment[clip], visited):
                assignment[clip] = event
                return True
        return False

    return sum(assign(event, set()) for event in range(len(expected)))


def contrast_pairs(item, times, scores):
    points = item.get("event_points_ms", [])
    positives = item.get("contrast_positive_ms", item["expected_ms"])
    positives = positives + [[point - 500, point + 500] for point in points]
    results = []
    for pos_start, pos_end in positives:
        for neg_start, neg_end in item.get("hard_negatives_ms", []):
            # Same frame count, centred on each annotated window.
            duration = min(pos_end - pos_start, neg_end - neg_start)
            windows = []
            for start, end in ((pos_start, pos_end), (neg_start, neg_end)):
                center = (start + end) // 2
                selected = np.flatnonzero((times >= start) & (times < end))
                selected = selected[np.argsort(np.abs(times[selected] - center), kind="stable")]
                windows.append(scores[selected[:max(1, duration // 500)]])
            if min(map(len, windows)) == 0:
                continue
            count = min(map(len, windows))
            positive, negative = [window[:count] for window in windows]
            results.append({"positive_ms": [pos_start, pos_end], "negative_ms": [neg_start, neg_end],
                            "frames_per_window": count,
                            "mean_margin": float(positive.mean() - negative.mean()),
                            "peak_margin": float(positive.max() - negative.max())})
    return results


def audit(item, cache, classes):
    case, interval, times, vectors, similarity = load_case(item, cache, classes)
    path = classes / "evidence.bin"
    write_evidence(path, times, vectors, similarity)
    clips = android_candidates(case, classes, path, interval_ms=interval)
    ranked = ranked_by_peak(clips, times, similarity)
    shortlist = ranked[:8]
    row = result_row(case, clips)
    expected = row["expected"]
    row.update({
        "group": item["group_id"],
        "cohort": item.get("cohort", "unspecified"),
        "point_only": not expected and bool(item.get("event_points_ms")),
        "empty_verified": not expected and bool(item.get("annotation_complete")),
        "shortlist_count": len(shortlist),
        "shortlist_oracle": oracle_hits(expected, shortlist),
        "all_oracle": oracle_hits(expected, clips),
        "confirmed_oracle": oracle_hits(expected, [c for c in clips if not c["needs_review"]]),
        "shortlist_confirmed_hits": score(expected, shortlist)["correct"],
        "contrasts": contrast_pairs(item, times, similarity),
    })
    return row


def summarize(rows):
    pairs = [pair for row in rows for pair in row["contrasts"]]
    empty = [row for row in rows if row["empty_verified"]]
    repeated = [row for row in rows if len(row["expected"]) > 1]
    return {
        "original_groups": len({row["group"] for row in rows}),
        "queries": len(rows),
        "expected_intervals": sum(len(row["expected"]) for row in rows),
        "sampled_intervals": sum(row["sampled"] for row in rows),
        "touched_intervals": sum(row["touched"] for row in rows),
        "shortlist_oracle_hits": sum(row["shortlist_oracle"] for row in rows),
        "all_candidate_oracle_hits": sum(row["all_oracle"] for row in rows),
        "confirmed_oracle_hits": sum(row["confirmed_oracle"] for row in rows),
        "actual_confirmed_hits": sum(row["correct"]["correct"] for row in rows),
        "multiple_intervals_queries": len(repeated),
        "multiple_all_in_shortlist": sum(row["shortlist_oracle"] == len(row["expected"]) for row in repeated),
        "verified_no_match_queries": len(empty),
        "verified_no_match_with_confirmed": sum(any(not clip["needs_review"] for clip in row["clips"])
                                               for row in empty),
        "point_only_queries": sum(row["point_only"] for row in rows),
        "contrast_queries": sum(bool(row["contrasts"]) for row in rows),
        "contrast_pairs": len(pairs),
        "higher_positive_mean": sum(pair["mean_margin"] > 0 for pair in pairs),
        "higher_positive_peak": sum(pair["peak_margin"] > 0 for pair in pairs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, items = load_manifest(args.manifest)
    cohorts = defaultdict(list)
    with TemporaryDirectory(prefix="scene-window-") as directory:
        classes = Path(directory)
        build_baseline(classes)
        rows = [audit(item, args.cache, classes) for item in items]
    for row in rows:
        cohorts[row["cohort"]].append(row)
    report = {"protocol": "500 ms CPU frame cache; Android candidate/boundary replay; one-to-one tIoU >= 0.5; "
                          "at most eight returned candidates ranked by peak; exploratory cohorts, not a blind test",
              "summary": summarize(rows), "cohorts": {key: summarize(part) for key, part in cohorts.items()},
              "queries": rows}
    save_json(args.output, report)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

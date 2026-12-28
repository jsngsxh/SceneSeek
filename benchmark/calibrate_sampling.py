"""Fit a duration-based sampling schedule to cached regression footage and timing simulations."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmark.run import score
from benchmark.temporal_features import FEATURE_DIR, load_cases, query_cache_key
from benchmark.train_temporal import Case, android_candidates, build_baseline


def interval_for(duration_ms: int, scale_ms: int, budget: int) -> int:
    smooth = (1000 if duration_ms <= 10_000
              else 250 * math.floor(4 * math.sqrt(1 + (duration_ms - 10_000) / scale_ms) + .5))
    minimum = 250 * math.ceil(duration_ms / (budget * 250))
    return max(smooth, minimum)


def midpoints(duration_ms: int, interval_ms: int) -> np.ndarray:
    starts = np.arange(0, duration_ms, interval_ms)
    return starts + np.minimum(interval_ms, duration_ms - starts) // 2


def nearest(times: np.ndarray, targets: np.ndarray) -> np.ndarray:
    after = np.clip(np.searchsorted(times, targets), 0, len(times) - 1)
    before = np.maximum(0, after - 1)
    return np.where(np.abs(times[before] - targets) <= np.abs(times[after] - targets), before, after)


def load_regressions(cache: Path) -> list:
    _, cases, _ = load_cases()
    rows = []
    for item in cases:
        visual = cache / f'video-{item["source"]}.npz'
        query = cache / f'query-{query_cache_key(item["query"])}.npz'
        if not visual.is_file() or not query.is_file():
            continue
        with np.load(visual, allow_pickle=False) as video, np.load(query, allow_pickle=False) as text:
            rows.append((item, int(video["duration_ms"]), video["ms"], video["frames"], text["embedding"]))
    return rows


def replay(rows, classes: Path, stride) -> dict:
    confirmed, candidates, wrong, frames, total = 0, 0, 0, 0, 0
    for item, duration, times, vectors, query in rows:
        interval = stride(duration)
        positions = midpoints(duration, interval)
        sampled = vectors[nearest(times, positions)]
        similarities = sampled @ query
        adjacent = np.r_[1.0, np.einsum("ij,ij->i", sampled[:-1], sampled[1:])]
        case = Case(item, item["source"], positions, duration, similarities, np.empty(0), adjacent)
        clips = android_candidates(case, classes, interval_ms=interval)
        result = score(item["expected_ms"], clips)
        confirmed += result["correct"]
        wrong += result["false_positives"]
        candidates += score(item["expected_ms"], [{**clip, "needs_review": False} for clip in clips])["correct"]
        total += len(item["expected_ms"])
        frames += len(positions)
    return {"queries": len(rows), "events": total, "candidate_hits": candidates,
            "confirmed_hits": confirmed, "false_confirmed": wrong, "scan_frames": frames}


def coverage(duration: int, interval: int, visible_ms: int) -> float:
    starts = np.arange(0, duration - visible_ms + 1, 250)
    points = np.r_[midpoints(duration, interval), duration + visible_ms]
    return round(float(np.mean(points[np.searchsorted(points, starts)] < starts + visible_ms)), 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=FEATURE_DIR)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = load_regressions(args.cache)
    if len(rows) < 4:
        raise ValueError("需要至少四条带缓存的回归查询")
    durations = (5000, 30_000, 60_000, 120_000, 300_000, 600_000, 1_800_000)
    options = []
    measured = {}
    with TemporaryDirectory(prefix="sceneseek-sampling-") as tmp:
        classes = Path(tmp)
        build_baseline(classes)
        baseline = replay(rows, classes, lambda duration: max(2500, (duration + 159) // 160))

        def measure(scales, budgets):
            for budget in budgets:
                for scale in scales:
                    if any(row["budget"] == budget and row["scale_ms"] == scale for row in options):
                        continue
                    measure_one(scale, budget)

        def measure_one(scale, budget):
            def stride(duration):
                return interval_for(duration, scale, budget)

            intervals_on_replays = tuple(stride(duration) for _, duration, *_ in rows)
            if intervals_on_replays not in measured:
                measured[intervals_on_replays] = replay(rows, classes, stride)
            intervals = [stride(duration) for duration in durations]
            counts = [len(midpoints(duration, interval)) for duration, interval in zip(durations, intervals)]
            options.append({"scale_ms": scale, "budget": budget, **measured[intervals_on_replays],
                            "sample_counts": counts, "intervals_ms": intervals,
                            "long_15s_coverage": coverage(durations[-1], intervals[-1], 15000)})

        def best_curve():
            acceptable = [row for row in options if row["long_15s_coverage"] >= 0.99
                          and row["confirmed_hits"] >= baseline["confirmed_hits"]
                          and row["intervals_ms"][3] >= 1500]
            if not acceptable:
                raise ValueError("当前测试中没有满足命中与长片覆盖约束的曲线")
            return max(acceptable, key=lambda row: (
                row["confirmed_hits"] - row["false_confirmed"], row["candidate_hits"],
                -sum(row["sample_counts"]), -row["scan_frames"]))

        measure((18_000, 24_000, 32_000, 45_000, 60_000, 90_000), (96, 112, 128, 144, 160))
        seed = best_curve()
        measure((seed["scale_ms"] - 10_000, seed["scale_ms"], seed["scale_ms"] + 10_000,
                 seed["scale_ms"] + 25_000, seed["scale_ms"] + 50_000),
                range(seed["budget"] - 12, seed["budget"] + 5, 4))
        selected = best_curve()
    result = {"baseline": baseline, "durations_ms": durations, "selected": selected, "tested_curves": len(options),
              "options": options,
              "long_coverage_simulation": {str(span): coverage(durations[-1], selected["intervals_ms"][-1], span)
                                           for span in (2000, 5000, 15000, 30000)},
              "replay": "existing local cached videos, nearest frames, candidate midpoint bounds; long coverage models temporal placement only"}
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "options"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

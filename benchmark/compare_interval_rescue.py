"""Test limited proposal replacement with frozen Android candidate budgets."""

import argparse
from collections import defaultdict
from hashlib import file_digest
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmark.compare_ranker_replay import load_case
from benchmark.diagnose_windows import audit
from benchmark.temporal_features import load_manifest
from benchmark.train_interval_prototype import assess, interval_case, metrics, predictions
from benchmark.train_temporal import Model, android_candidates, build_baseline, fit, read_case
from benchmark.youku_corpus import save_json
from sceneseek.search import temporal_iou


def peak(case, probability, clip):
    mask = (case.times >= clip["start_ms"]) & (case.times < clip["end_ms"])
    return float(probability[mask, 0].max()) if mask.any() else 0.0


def rescue(case, baseline, probability, candidate_threshold, confirm_threshold, margin):
    """Preserve confirmed clips and exchange at most one uncertain slot for a disjoint proposal."""
    proposals = predictions(case, probability, candidate_threshold, confirm_threshold)
    tentative = [clip for clip in baseline if clip["needs_review"]]
    if not tentative:
        return baseline
    weakest = min(tentative, key=lambda clip: peak(case, probability, clip))
    others = [clip for clip in baseline if clip is not weakest]

    def overlaps(clip, neighbor):
        return min(clip["end_ms"], neighbor["end_ms"]) > max(clip["start_ms"], neighbor["start_ms"])

    separate = any(word in case.metadata["query"] for word in ("每次", "分别", "单独"))
    if not separate:
        for left, right in zip(baseline, baseline[1:]):
            gap = right["start_ms"] - left["end_ms"]
            if not left["needs_review"] or not right["needs_review"] or not 0 < gap <= 1500:
                continue
            remaining = [clip for clip in baseline if clip is not left and clip is not right]
            for clip in proposals:
                if (not clip["needs_review"] and clip["start_ms"] <= left["start_ms"]
                        and clip["end_ms"] >= right["end_ms"]
                        and not any(overlaps(clip, other) for other in remaining)):
                    return sorted([*remaining, {**clip, "clip_id": left["clip_id"]}],
                                  key=lambda candidate: candidate["start_ms"])

    eligible = [
        clip for clip in proposals
        if not any(overlaps(clip, other) for other in others)
        and temporal_iou(clip["start_ms"], clip["end_ms"], weakest["start_ms"], weakest["end_ms"]) < .5
        and peak(case, probability, clip) >= peak(case, probability, weakest) + margin
    ]
    if not eligible:
        return baseline
    selected = max(eligible, key=lambda clip: peak(case, probability, clip))
    return sorted([*others, {**selected, "clip_id": weakest["clip_id"]}], key=lambda clip: clip["start_ms"])


def change_counts(baseline, revised):
    changes = defaultdict(int)
    for old, new in zip(baseline, revised, strict=True):
        old_hits = {match["expected_index"] for match in old["correct"]["matches"]}
        new_hits = {match["expected_index"] for match in new["correct"]["matches"]}
        changes["confirmed_events_recovered"] += len(new_hits - old_hits)
        changes["confirmed_events_lost"] += len(old_hits - new_hits)
        changes["changed_requests"] += old["clips"] != new["clips"]
    return dict(changes)


def fit_model(root, train, extra):
    checkpoint = root / "interval-rescue-weights.npz"
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as handle:
            return Model(*(handle[name] for name in ("mean", "scale", "weights", "bias")))
    cached = [interval_case(read_case(root / "train-cpu", {"group": x["group_id"]}, x)) for x in train]
    additions = [interval_case(read_case(root / "supplement/features", {"group": x["group_id"]}, x))
                 for x in extra]
    # A fixed weight gives the small set of annotated empty requests a non-negligible gradient.
    model = fit(cached + additions * 16, temporal=True)
    with checkpoint.with_suffix(".part").open("wb") as stream:
        np.savez_compressed(stream, mean=model.mean, scale=model.scale, weights=model.weights, bias=model.bias)
    checkpoint.with_suffix(".part").replace(checkpoint)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    load = lambda path: load_manifest(path)[1]
    train = load(root / "train-culture.json") + load(root / "train-broad.json")
    extra = load(root / "supplement/train-verified.json")
    public_dev = load(root / "supplement/dev-verified.json")
    dev = load(root / "validation.json")
    test = load(root / "diagnosis-cases.json")
    groups = [{row["group_id"] for row in rows} for rows in (train + extra, public_dev, dev, test)]
    if any(a & b for i, a in enumerate(groups) for b in groups[i + 1:]):
        raise ValueError("Overlapping source videos")
    model = fit_model(root, train, extra)
    print("Weights saved. Calibrating without reading the frozen set.", flush=True)

    grid = list(product((.60, .75, .85), (.85, .95), (.00, .05)))
    with TemporaryDirectory(prefix="sceneseek-rescue-") as tmp:
        classes = Path(tmp)
        build_baseline(classes)
        validated = []
        for item in dev:
            case, *_ = load_case(item, root / "evidence", classes)
            original = audit(item, root / "evidence", classes)
            validated.append((case, model.predict(interval_case(case).features), original))

        public = []
        for item in public_dev:
            case = read_case(root / "supplement/features", {"group": item["group_id"]}, item)
            original = assess(case, android_candidates(case, classes, interval_ms=2000))
            public.append((case, model.predict(interval_case(case).features), original))

        baseline = metrics([row for _, _, row in validated])
        public_baseline = metrics([row for _, _, row in public])
        tuning = []
        for params in grid:
            def compare(rows):
                return metrics([assess(case, rescue(case, row["clips"], probability, *params))
                                for case, probability, row in rows])
            result = compare(validated)
            supplement = compare(public)
            tuning.append({"settings": params, "validation": result, "public_validation": supplement})
        eligible = [entry for entry in tuning if
                    entry["validation"]["unmatched_confirmed"] <= baseline["unmatched_confirmed"]
                    and entry["public_validation"]["verified_no_match_with_confirmed"]
                    <= public_baseline["verified_no_match_with_confirmed"]]
        if not eligible:
            save_json(root / "interval-rescue-report.json", {"status": "failed-validation",
                      "validation_baseline": baseline, "public_baseline": public_baseline, "tuning": tuning})
            print("No setting meets calibration error guardrails. Frozen regression was not replayed.", flush=True)
            return
        selected = max(eligible, key=lambda row: (row["validation"]["shortlist_oracle_hits"],
                       row["validation"]["actual_confirmed_hits"], row["public_validation"]["shortlist_oracle_hits"],
                       -row["validation"]["unmatched_confirmed"]))
        raw_baseline = json.loads((root / "diagnosis-result.json").read_text())
        originals = {row["id"]: row for row in raw_baseline["queries"]}
        assert set(originals) == {item["id"] for item in test}
        paired = defaultdict(lambda: ([], []))
        all_old, all_new = [], []
        for item in test:
            case, *_ = load_case(item, root / "evidence", classes)
            original = originals[item["id"]]
            newer = rescue(case, original["clips"], model.predict(interval_case(case).features), *selected["settings"])
            if len(newer) > len(original["clips"]):
                raise ValueError("The fixed per-query candidate budget changed")
            result = assess(case, newer)
            a, b = paired[item["cohort"]]
            a.append(original)
            b.append(result)
            all_old.append(original)
            all_new.append(result)

    def match_report(a, b):
        return {"baseline": metrics(a), "rescued": metrics(b), "changes": change_counts(a, b)}

    output = {
        "status": "evaluated",
        "method": "One uncertain-slot replacement or continuous-clip join; preserve confirmed intervals and cap each query at its original budget",
        "training": {"old_queries": len(train), "supplemental_queries": len(extra), "supplemental_weight": 16,
                     "supplemental_verified_empty": sum(not row["expected_ms"] for row in extra)},
        "validation_baseline": baseline, "public_baseline": public_baseline, "selected": selected, "tuning": tuning,
        "frozen_regression": match_report(all_old, all_new),
        "by_cohort": {cohort: match_report(*items) for cohort, items in paired.items()},
    }
    save_json(root / "interval-rescue-report.json", output)
    with (root / "interval-rescue-report.json").open("rb") as stream:
        print("REPORT SHA256", file_digest(stream, "sha256").hexdigest(), flush=True)
    print(json.dumps(output["frozen_regression"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

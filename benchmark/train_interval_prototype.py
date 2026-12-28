"""Fit one CPU interval prototype and evaluate it without tuning on the diagnosis set."""

import argparse
from collections import defaultdict
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmark.compare_ranker_replay import load_case, result_row
from benchmark.diagnose_windows import oracle_hits, summarize
from benchmark.run import score
from benchmark.temporal_features import load_manifest
from benchmark.train_temporal import Model, build_baseline, decode, fit, read_case
from benchmark.youku_corpus import save_json


def interval_case(case):
    """Add interactions between local score, context and adjacent visual changes."""
    features = case.features
    before, after = features[:, 9], features[:, 10]
    return replace(case, features=np.column_stack((
        features, before * after, features[:, 1] * before, features[:, 1] * after,
        features[:, 1] * features[:, -2], features[:, 1] * features[:, -1],
        np.minimum(before, after), np.maximum(before, after),
    )))


def predictions(case, probabilities, threshold, confirm_at):
    clips = decode(probabilities, case.edges, threshold)
    ranked = []
    active = probabilities[:, 0]
    for clip in clips:
        mask = (case.times >= clip["start_ms"]) & (case.times < clip["end_ms"])
        if mask.any():
            peak = float(active[mask].max())
            ranked.append((peak, {**clip, "needs_review": peak < confirm_at}))
    ranked.sort(key=lambda pair: (-pair[0], pair[1]["start_ms"]))
    return sorted([clip for _, clip in ranked[:8]], key=lambda clip: clip["start_ms"])


def assess(case, clips):
    row = result_row(case, clips)
    row.update(group=case.group, empty_verified=row["complete"] and not row["expected"],
               point_only=False, contrasts=[], shortlist_oracle=oracle_hits(row["expected"], clips),
               all_oracle=oracle_hits(row["expected"], clips),
               confirmed_oracle=oracle_hits(row["expected"], [c for c in clips if not c["needs_review"]]))
    return row


def metrics(rows):
    values = summarize(rows)
    values["all_requests_correct"] = sum(
        row["complete"] and row["correct"]["missed"] == 0 and row["candidate"]["false_positives"] == 0
        for row in rows)
    values["all_multiple_confirmed"] = sum(
        len(row["expected"]) > 1 and row["correct"]["missed"] == 0 for row in rows)
    values["unmatched_confirmed"] = sum(row["correct"]["false_positives"] for row in rows)
    values["candidates_returned"] = sum(len(row["clips"]) for row in rows)
    return values


def pick_thresholds(calibration, baseline, model):
    settings = product((.25, .35, .45, .55, .65, .75, .85, .90, .95),
                       (.50, .60, .70, .80, .90, .95, .98))
    results = {}
    inputs = [(case, model.predict(case.features)) for case in calibration]
    for threshold, confirm_at in settings:
        if confirm_at < threshold:
            continue
        selections = [assess(case, predictions(case, probability, threshold, confirm_at))
                      for case, probability in inputs]
        results[(threshold, confirm_at)] = metrics(selections)
    eligible = [p for p, m in results.items()
                if m["unmatched_confirmed"] <= baseline["unmatched_confirmed"] + 2
                and m["candidates_returned"] <= baseline["candidates_returned"]]
    if not eligible:
        raise ValueError("No calibration option fits the baseline output budget")
    chosen = max(eligible, key=lambda p: (results[p]["actual_confirmed_hits"], results[p]["shortlist_oracle_hits"],
                                          -results[p]["unmatched_confirmed"], -results[p]["candidates_returned"]))
    return chosen, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    root = args.root
    _, training_culture = load_manifest(root / "train-culture.json")
    _, training_broad = load_manifest(root / "train-broad.json")
    _, calibration = load_manifest(root / "validation.json")
    _, diagnosis = load_manifest(root / "diagnosis-cases.json")
    sets = [{row["group_id"] for row in items}
            for items in (training_culture + training_broad, calibration, diagnosis)]
    if any(left & right for index, left in enumerate(sets) for right in sets[index+1:]):
        raise ValueError("Overlapping original videos")
    checkpoint = root / "interval-prototype-fit.npz"
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as saved:
            model = Model(*(saved[key] for key in ("mean", "scale", "weights", "bias")))
    else:
        train = [interval_case(read_case(root / "train-cpu", {"group": row["group_id"]}, row))
                 for row in training_culture + training_broad]
        print(f"Training from {len(sets[0])} originals, {len(train)} queries", flush=True)
        model = fit(train, temporal=True)
        del train
        with checkpoint.with_suffix(".part").open("wb") as stream:
            np.savez_compressed(stream, mean=model.mean, scale=model.scale, weights=model.weights, bias=model.bias)
        checkpoint.with_suffix(".part").replace(checkpoint)
    print("Fit complete. Selecting thresholds on validation.", flush=True)
    evidence = root / "evidence"
    with TemporaryDirectory(prefix="scene-interval-prototype-") as name:
        classes = Path(name)
        build_baseline(classes)
        prior = json.loads((root / "replay-broad.json").read_text())["dev"]["baseline"]
        if len(calibration) != prior["queries"]:
            raise ValueError("Cached validation baseline differs from current validation")
        old_dev = {**prior, "candidates_returned": sum(prior[key] for key in
                  ("confirmed_hits", "unmatched_confirmed", "needs_review"))}
        dev = [interval_case(load_case(row, evidence, classes)[0]) for row in calibration]
        parameters, alternatives = pick_thresholds(dev, old_dev, model)
        reference = json.loads((root / "diagnosis-result.json").read_text())
        baseline = {row["id"]: row for row in reference["queries"]}
        if set(baseline) != {row["id"] for row in diagnosis}:
            raise ValueError("Frozen baseline IDs differ")
        groups = defaultdict(lambda: {"baseline": [], "prototype": []})
        rows = []
        print(f"Validation finalized at {parameters}. Running frozen diagnosis.", flush=True)
        for item in diagnosis:
            case = interval_case(load_case(item, evidence, classes)[0])
            row = assess(case, predictions(case, model.predict(case.features), *parameters))
            rows.append(row)
            groups[item["cohort"]]["baseline"].append(baseline[item["id"]])
            groups[item["cohort"]]["prototype"].append(row)
    result = {
        "setup": "Frozen CPU EmbeddingGemma, nonlinear local temporal features, three interval heads; "
                 "thresholds selected on separate validation with existing candidate and confirmation budgets; "
                 "the 60-query diagnostic is a regression, not a new blind release test",
        "training": {"originals": len(sets[0]), "queries": len(training_culture) + len(training_broad),
                     "verified_no_match_queries": sum(r.get("annotation_complete") is True and not r["expected_ms"]
                                                      for r in training_culture + training_broad)},
        "thresholds": {"candidate": parameters[0], "confirmed": parameters[1]},
        "validation": {"baseline": old_dev, "selected": alternatives[parameters],
                       "alternatives": [{"candidate": p[0], "confirmed": p[1], **m}
                                        for p, m in alternatives.items()]},
        "diagnosis": {"baseline": metrics(list(baseline.values())), "prototype": metrics(rows)},
        "by_cohort": {key: {name: metrics(group) for name, group in methods.items()}
                      for key, methods in groups.items()},
    }
    np.savez_compressed(root / "interval-prototype.npz", mean=model.mean, scale=model.scale,
                        weights=model.weights, bias=model.bias, thresholds=parameters)
    save_json(root / "interval-prototype-report.json", result)
    save_json(root / "interval-prototype-detail.json", rows)
    print(json.dumps(result["diagnosis"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

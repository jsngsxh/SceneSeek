"""Train a small offline candidate classifier with video-group cross-validation."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmark.run import score
from benchmark.temporal_features import load_manifest, query_cache_key
from benchmark.train_temporal import android_candidates, build_baseline, read_case, sigmoid
from sceneseek.search import temporal_iou


def features(times, values, first, last):
    mask = (times >= first) & (times < last)
    inside = values[mask]
    if not len(inside):
        inside = values[[int(np.argmin(abs(times - (first + last) / 2)))]]
    peak, mean, low = float(inside.max()), float(inside.mean()), float(inside.min())
    sorted_scores = np.sort(values)
    background = sorted_scores[2 * (len(values) - 1) // 5]
    upper = sorted_scores[9 * (len(values) - 1) // 10]
    local = values[(times >= first - 3000) & (times < last + 3000) & ~mask]
    return [peak, mean, low, peak - background, mean - upper,
            peak - (float(local.mean()) if len(local) else background),
            np.log1p((last - first) / 1000), peak - low]


def overlap(window, spans):
    return max((temporal_iou(window["start_ms"], window["end_ms"], *span) for span in spans), default=0.0)


def candidate_features(case, cache, representation):
    if representation == "scores":
        return lambda clip: features(case.times, case.similarity, clip["start_ms"], clip["end_ms"]), 8

    query_name = query_cache_key(case.metadata["query"])
    with np.load(cache / f"query-{query_name}.npz", allow_pickle=False) as stored, \
            np.load(cache / f'video-{case.metadata["source"]}.npz', allow_pickle=False) as video:
        query = stored["embedding"]
        frames = video["frames"]
    interaction = frames * query
    groups = np.arange(len(query)) % 48
    projected = np.stack([interaction[:, groups == index].sum(axis=1) for index in range(48)], axis=1)
    gaps = 1 - case.adjacent_similarity

    def vector(clip):
        first, last = clip["start_ms"], clip["end_ms"]
        base = features(case.times, case.similarity, first, last)
        selected = (case.times >= first) & (case.times < last)
        if not selected.any():
            selected[int(np.argmin(abs(case.times - (first + last) / 2)))] = True
        movement = gaps[selected]
        return [*base, movement.mean(), movement.max(), *projected[selected].mean(axis=0)]

    return vector, 58


def examples(case, clips):
    truth = case.metadata["expected_ms"]
    background = case.metadata.get("background_ms", [])
    complete = case.metadata.get("annotation_complete") is True
    for clip in clips:
        iou = overlap(clip, truth)
        if iou >= 0.5:
            yield clip, 1, 1.0
        elif iou < 0.10 and (complete or overlap(clip, background) >= 0.35):
            yield clip, 0, 1.0 if complete else 0.5
    for label, spans in ((1, truth), (0, background)):
        for start, stop in spans:
            if label == 0 and not ((case.times >= start) & (case.times < stop) & (case.similarity >= 0.68)).any():
                continue
            yield {"start_ms": start, "end_ms": stop}, label, 0.30 if label else 0.10


def fit(x, label, weight, regularization):
    mean = np.average(x, axis=0, weights=weight)
    scale = np.maximum(np.sqrt(np.average((x - mean) ** 2, axis=0, weights=weight)), 1e-4)
    x = (x - mean) / scale
    coef = np.zeros(x.shape[1])
    bias = 0.0
    for _ in range(550):
        delta = (sigmoid(x @ coef + bias) - label) * weight / weight.sum()
        coef -= 0.2 * (x.T @ delta + regularization * coef)
        bias -= 0.2 * delta.sum()
    combined = coef / scale
    return combined, float(bias - combined @ mean)


def decisions(rows, probability, reject, confirm):
    return [
        {**clip, "needs_review": p < reject or (clip["needs_review"] and p < confirm)}
        for clip, p in zip(rows, probability)
    ]


def train(dev_manifest, dev_cache, test_manifest, test_cache, test_replay, output, representation):
    dev_sources, dev_items = load_manifest(dev_manifest)
    train_rows, candidates = [], []
    with TemporaryDirectory(prefix="sceneseek-gate-") as directory:
        classes = Path(directory)
        build_baseline(classes)
        for item in dev_items:
            case = read_case(dev_cache, dev_sources[item["source"]], item)
            clips = android_candidates(case, classes)
            featurize, width = candidate_features(case, dev_cache, representation)
            candidates.append((case.group, item, clips, np.asarray([featurize(clip) for clip in clips]).reshape(-1, width)))
            for clip, label, weight in examples(case, clips):
                train_rows.append((case.group, featurize(clip), label, weight))

    x = np.asarray([r[1] for r in train_rows])
    labels = np.asarray([r[2] for r in train_rows])
    weights = np.asarray([r[3] for r in train_rows])
    groups = np.asarray([r[0] for r in train_rows])
    options = []
    baseline_hits = sum(score(item["expected_ms"], clips)["correct"] for _, item, clips, _ in candidates)
    for reg in ((0.08, 0.25, 0.75) if representation == "interaction" else (0.02, 0.08, 0.25)):
        folds = {key: fit(x[groups != key], labels[groups != key], weights[groups != key], reg)
                 for key in set(groups)}
        probabilities = [sigmoid(matrix @ folds[group][0] + folds[group][1])
                         for group, _, _, matrix in candidates]
        for reject in (0.0, 0.20, 0.35, 0.45, 0.55, 0.65):
            for confirm in (0.50, 0.60, 0.70, 0.80, 1.0):
                if confirm < reject:
                    continue
                true_hits, weak_errors, exact_errors, empty_errors, total_confirmed = 0, 0, 0, 0, 0
                for (_, item, clips, _), predictions in zip(candidates, probabilities):
                    selected = decisions(clips, predictions, reject, confirm)
                    measured = score(item["expected_ms"], selected)
                    true_hits += measured["correct"]
                    final = [clip for clip in selected if not clip["needs_review"]]
                    total_confirmed += len(final)
                    if item.get("annotation_complete") is True:
                        exact_errors += measured["false_positives"]
                        empty_errors += not item["expected_ms"] and bool(final)
                    else:
                        weak_errors += sum(overlap(clip, item.get("background_ms", [])) >= 0.35
                                           and overlap(clip, item["expected_ms"]) < 0.1 for clip in final)
                if true_hits >= baseline_hits:
                    objective = true_hits - exact_errors - 2 * empty_errors - .4 * weak_errors
                    options.append((objective, true_hits, -empty_errors, -exact_errors, -weak_errors,
                                    -total_confirmed, reg, reject, confirm))

    test_sources, test_items = load_manifest(test_manifest)
    replay = {row["id"]: row for row in json.loads(test_replay.read_text())}
    pool = []
    with TemporaryDirectory(prefix="sceneseek-gate-") as directory:
        classes = Path(directory)
        build_baseline(classes)
        for item in test_items:
            case = read_case(test_cache, test_sources[item["source"]], item)
            clips = android_candidates(case, classes)
            resolved = {clip["clip_id"]: clip for clip in replay[item["id"]]["candidates"]}
            assert {clip["clip_id"] for clip in clips} == set(resolved)
            featurize, width = candidate_features(case, test_cache, representation)
            matrix = np.asarray([featurize(clip) for clip in clips]).reshape(-1, width)
            pool.append((item, [resolved[clip["clip_id"]] for clip in clips], matrix))

    def report(coef, bias, reject, confirm):
        total = dict(hits=0, wrong=0, empty_errors=0, all_events_for_multi=0)
        for item, clips, matrix in pool:
            judged = decisions(clips, sigmoid(matrix @ coef + bias), reject, confirm)
            result = score(item["expected_ms"], judged)
            total["hits"] += result["correct"]
            total["wrong"] += result["false_positives"]
            total["empty_errors"] += not item["expected_ms"] and result["false_positives"] > 0
            total["all_events_for_multi"] += len(item["expected_ms"]) > 1 and result["missed"] == 0
        return total

    quality, hits, empty, exact, weak, total, reg, reject, confirm = max(options)
    coef, bias = fit(x, labels, weights, reg)
    selected = {"dev": {"hits": hits, "baseline_hits": baseline_hits, "empty_errors": -empty,
                        "exact_errors": -exact, "weak_errors": -weak, "confirmed": -total, "objective": quality},
                "weights": coef.tolist(), "bias": bias, "reject": reject, "confirm": confirm,
                "acceptance": report(coef, bias, reject, confirm)}
    result = {"training_examples": len(train_rows), "training_videos": len(set(groups)),
              "representation": representation, "control": report(np.zeros(x.shape[1]), 0, 0, 1),
              "dev_selected": selected}
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--representation", choices=("scores", "interaction"), default="scores")
    for name in ("dev-manifest", "dev-cache", "test-manifest", "test-cache", "test-replay", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()

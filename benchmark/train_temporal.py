"""Train and evaluate a small temporal model over frozen visual features."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from benchmark.quality_gate import evaluate
from benchmark.run import score
from benchmark.temporal_features import FEATURE_DIR, INTERVAL_MS, ROOT, load_cases, load_manifest, query_cache_key

THRESHOLD = 0.60
BOUNDARY_THRESHOLD = 0.62
REGULARIZATION = 0.12


@dataclass(frozen=True)
class Case:
    metadata: dict
    group: str
    times: np.ndarray
    duration_ms: int
    similarity: np.ndarray
    features: np.ndarray
    adjacent_similarity: np.ndarray | None = None

    @property
    def edges(self) -> np.ndarray:
        return np.r_[0, (self.times[:-1] + self.times[1:]) // 2, self.duration_ms]


def temporal_features(frames: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scores = frames @ query
    centers = np.arange(len(scores))
    window = scores[np.clip(centers[:, None] + np.arange(-3, 4), 0, len(scores) - 1)]
    background, upper = np.quantile(scores, [0.40, 0.90])
    before = window[:, :3].mean(axis=1)
    after = window[:, 4:].mean(axis=1)
    changes = 1 - np.einsum("ij,ij->i", frames[1:], frames[:-1])
    features = np.column_stack((
        scores, scores - background, np.full_like(scores, upper - background),
        window[:, :3], window[:, 4:],
        before - background, after - background, after - before,
        np.r_[0, changes], np.r_[changes, 0],
    ))
    return scores, features


def read_case(cache: Path, source: dict, metadata: dict) -> Case:
    query_file = cache / f'query-{query_cache_key(metadata["query"])}.npz'
    with np.load(cache / f'video-{metadata["source"]}.npz', allow_pickle=False) as video, \
            np.load(query_file, allow_pickle=False) as query:
        scores, features = temporal_features(video["frames"], query["embedding"])
        return Case(metadata, source["group"], video["ms"], int(video["duration_ms"]), scores, features,
                    1 - features[:, -2])


def targets(case: Case) -> np.ndarray:
    labels = np.zeros((len(case.times), 3))
    edges = case.edges[:-1]
    for start, end in case.metadata["expected_ms"]:
        inside = (case.times >= start) & (case.times < end)
        labels[inside, 0] = 1
        labels[np.argmin(np.abs(edges - start)), 1] = 1
        if end != case.duration_ms:
            labels[np.argmin(np.abs(edges - end)), 2] = 1
    return labels


def supervision(case: Case, target: np.ndarray) -> np.ndarray:
    if case.metadata.get("annotation_complete", True):
        return np.ones_like(target)
    weights = np.zeros_like(target)
    for start, end in case.metadata.get("background_ms", []):
        weights[(case.times >= start) & (case.times < end)] = 0.25
    # Adjacent frames within an annotated moment are useful negatives for its boundary heads.
    active = (target[:, 0] == 1)
    weights[active, 1:] = 0.5
    weights[target == 1] = 1
    return weights


def sigmoid(value: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(value, -40, 40)))


@dataclass(frozen=True)
class Model:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: np.ndarray

    def predict(self, features: np.ndarray) -> np.ndarray:
        items = features[:, :len(self.mean)]
        return sigmoid(((items - self.mean) / self.scale) @ self.weights + self.bias)


def fit(cases: list[Case], *, temporal: bool) -> Model:
    width = cases[0].features.shape[1] if temporal else 3
    outputs = 3 if temporal else 1
    inputs = np.concatenate([case.features[:, :width] for case in cases])
    mean = inputs.mean(axis=0)
    scale = np.maximum(inputs.std(axis=0), 1e-4)
    inputs = (inputs - mean) / scale
    weighted = []
    labels = []
    for case in cases:
        truth = targets(case)[:, :outputs]
        positives = truth.sum(axis=0)
        boost = np.clip(np.sqrt((len(truth) - positives) / np.maximum(1, positives)), 1, 12)
        item_weights = np.where(truth > 0, boost, 1.0) * supervision(case, truth)
        weighted.append(item_weights / np.maximum(1, item_weights.sum(axis=0)))
        labels.append(truth)
    item_weights = np.concatenate(weighted) / len(cases)
    target = np.concatenate(labels)
    weights = np.zeros((width, outputs))
    bias = np.full(outputs, -1.0)
    for _ in range(400):
        residual = (sigmoid(inputs @ weights + bias) - target) * item_weights
        weights -= 0.25 * (inputs.T @ residual + REGULARIZATION * weights)
        bias -= 0.25 * residual.sum(axis=0)
    return Model(mean, scale, weights, bias)


def find_boundary(scores: np.ndarray, original: int, lower: int, upper: int) -> int:
    # Refine locally so a boundary head cannot jump into an unrelated scene.
    indices = range(max(original - 1, lower), min(original + 1, upper, len(scores) - 1) + 1)
    if not indices or original == len(scores):
        return original
    best = max(indices, key=lambda index: scores[index] - 0.12 * abs(index - original))
    return best if scores[best] >= BOUNDARY_THRESHOLD else original


def clips_from_intervals(intervals) -> list[dict]:
    return [
        {"clip_id": f"clip-{index:03d}", "start_ms": start, "end_ms": end, "needs_review": review}
        for index, (start, end, review) in enumerate(intervals, 1)
        if end > start
    ]


def decode(probability: np.ndarray, edges: np.ndarray, threshold: float = THRESHOLD) -> list[dict]:
    active = probability[:, 0] >= threshold
    transitions = np.flatnonzero(np.diff(np.r_[False, active, False]))
    intervals = []
    for index in range(0, len(transitions), 2):
        start, end = transitions[index:index + 2]
        if probability.shape[1] == 3:
            lower = (transitions[index - 1] + start) // 2 if index else 0
            upper = (end + transitions[index + 2]) // 2 if index + 2 < len(transitions) else len(active)
            start = find_boundary(probability[:, 1], start, lower, end - 1)
            end = find_boundary(probability[:, 2], end, start + 1, upper)
        intervals.append((int(edges[start]), int(edges[end]), False))
    return clips_from_intervals(intervals)


def build_baseline(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "javac", "-d", str(directory),
        str(ROOT / "android/app/src/main/java/app/sceneseek/OfflineTimeline.java"),
        str(ROOT / "android/app/src/main/java/app/sceneseek/ClipBoundary.java"),
        str(ROOT / "android/app/src/main/java/app/sceneseek/SearchSampling.java"),
        str(ROOT / "android/tests/TemporalBaseline.java"),
    ], check=True)


def android_candidates(case: Case, classes: Path, dense_cache: Path | None = None,
                       *, interval_ms: int = INTERVAL_MS) -> list[dict]:
    separate = any(token in case.metadata["query"] for token in ("每次", "分别", "单独"))
    adjacent = case.adjacent_similarity if case.adjacent_similarity is not None else np.ones_like(case.similarity)
    frames = "".join(f"{time}\t{similarity:.9f}\t{previous:.9f}\n"
                     for time, similarity, previous in zip(case.times, case.similarity, adjacent))
    run = subprocess.run([
        "java", "-cp", str(classes), "app.sceneseek.TemporalBaseline",
        str(case.duration_ms), str(interval_ms), str(separate).lower(),
        *([str(dense_cache)] if dense_cache is not None else []),
    ], input=frames, text=True, capture_output=True, check=True)
    intervals = []
    for line in run.stdout.splitlines():
        start, end, review = line.split("\t")
        intervals.append((int(start), int(end), review == "true"))
    return clips_from_intervals(intervals)


def calibrate_threshold(cases: list[Case], *, temporal: bool) -> float:
    groups = sorted({case.group for case in cases})
    if len(groups) < 2:
        return THRESHOLD
    validation = []
    for group in groups:
        model = fit([case for case in cases if case.group != group], temporal=temporal)
        validation.extend((case, model.predict(case.features)) for case in cases if case.group == group)
    return select_threshold(validation)


def select_threshold(validation: list[tuple[Case, np.ndarray]]) -> float:
    def objective(threshold: float) -> tuple[float, int, float]:
        total = summarize([score(case.metadata["expected_ms"], decode(prob, case.edges, threshold))
                           for case, prob in validation])
        correct = total["correct"]
        denominator = max(1, 2 * correct + total["missed"] + total["false_positives"])
        return 2 * correct / denominator, -total["false_positives"], -abs(threshold - THRESHOLD)

    return max((step / 100 for step in range(10, 81, 5)), key=objective)


def summarize(rows: list[dict]) -> dict:
    counts = {key: sum(row[key] for row in rows) for key in ("correct", "missed", "false_positives", "needs_review")}
    matches = [match for row in rows for match in row["matches"]]
    counts.update({
        "start_mae_ms": round(sum(abs(match["start_error_ms"]) for match in matches) / len(matches)) if matches else None,
        "end_mae_ms": round(sum(abs(match["end_error_ms"]) for match in matches) / len(matches)) if matches else None,
    })
    return counts


def split_cases(cases: list[Case]) -> dict[str, list[Case]]:
    names = ("train", "dev", "test")
    assigned = {case.metadata["split"] for case in cases if "split" in case.metadata}
    if assigned and (assigned != set(names) or any("split" not in case.metadata for case in cases)):
        raise ValueError("批次须统一提供 train、dev、test 划分，或全部省略 split")
    groups = sorted({case.group for case in cases}, key=lambda group: sha256(group.encode()).digest())
    if len(groups) < 3:
        raise ValueError("训练、校准和测试至少需要三个独立原片组")
    inferred = {}
    if not assigned:
        held_out = max(1, len(groups) // 5)
        inferred = dict(zip(groups, ["test"] * held_out + ["dev"] * held_out + ["train"] * (len(groups) - 2 * held_out)))
    result: dict[str, list[Case]] = {name: [] for name in names}
    group_splits: dict[str, str] = {}
    for case in cases:
        split = case.metadata.get("split") or inferred[case.group]
        if group_splits.setdefault(case.group, split) != split:
            raise ValueError(f"同一原片组出现在多个划分中：{case.group}")
        result[split].append(case)
    return result


def batch_metrics(rows: list[dict]) -> dict:
    summary = {}
    for name in rows[0]["results"]:
        scores = [row["results"][name] for row in rows]
        result = summarize(scores)
        result["reference_recall"] = round(result["correct"] / max(1, result["correct"] + result["missed"]), 4)
        result["unmatched_predictions"] = result.pop("false_positives")
        result["confirmed_false_positives"] = sum(
            row["results"][name]["false_positives"] for row in rows if row["annotation_complete"]
        ) if any(row["annotation_complete"] for row in rows) else None
        summary[name] = result
    return summary


def run_batch(manifest: Path, cache: Path, output: Path) -> dict:
    sources, metadata = load_manifest(manifest)
    splits = split_cases([read_case(cache, sources[row["source"]], row) for row in metadata])
    models = {name: fit(splits["train"], temporal=temporal)
              for name, temporal in (("trained_frame", False), ("trained_temporal", True))}
    thresholds = {name: select_threshold([(case, model.predict(case.features)) for case in splits["dev"]])
                  for name, model in models.items()}
    classes = output / "baseline-classes"
    build_baseline(classes)
    rows = []
    for case in splits["test"]:
        expected = case.metadata["expected_ms"]
        predictions = {"android_candidates": android_candidates(case, classes)}
        predictions.update({name: decode(model.predict(case.features), case.edges, thresholds[name])
                            for name, model in models.items()})
        top = int(case.times[np.argmax(case.similarity)])
        rows.append({
            "id": case.metadata["id"], "group": case.group, "category": case.metadata.get("category", "custom"),
            "annotation_source": case.metadata.get("annotation_source", "custom"),
            "annotation_complete": case.metadata.get("annotation_complete", True),
            "top_frame_in_reference": any(start <= top < end for start, end in expected) if expected else None,
            "references_without_sample": sum(not np.any((case.times >= start) & (case.times < end))
                                             for start, end in expected),
            "results": {name: {"clips": clips, **score(expected, clips)} for name, clips in predictions.items()},
        })
    temporal_model = models["trained_temporal"]
    np.savez_compressed(output / "temporal-head.npz", mean=temporal_model.mean, scale=temporal_model.scale,
                        weights=temporal_model.weights, bias=temporal_model.bias, sample_interval_ms=INTERVAL_MS,
                        threshold=thresholds["trained_temporal"], boundary_threshold=BOUNDARY_THRESHOLD)
    return {
        "sampling_interval_ms": INTERVAL_MS,
        "splits": {name: {"queries": len(items), "groups": len({case.group for case in items})}
                   for name, items in splits.items()},
        "thresholds": thresholds, "summary": batch_metrics(rows),
        "by_category": {category: batch_metrics([row for row in rows if row["category"] == category])
                        for category in sorted({row["category"] for row in rows})},
        "test_groups_by_annotation_source": {
            source: len({row["group"] for row in rows if row["annotation_source"] == source})
            for source in sorted({row["annotation_source"] for row in rows})
        },
        "frame_diagnostics": {
            "positive_queries": sum(row["top_frame_in_reference"] is not None for row in rows),
            "top_frame_in_reference": sum(row["top_frame_in_reference"] is True for row in rows),
            "references_without_sample": sum(row["references_without_sample"] for row in rows),
        },
        "cases": rows,
    }


def run_pilot(cache: Path, output: Path, include_audit: bool, calibrated: bool) -> dict:
    sources, full, audit = load_cases()
    cases = [read_case(cache, sources[case["source"]], case) for case in full]
    groups = sorted({case.group for case in cases})
    if len(groups) < 2:
        raise ValueError("按原片分组的对照至少需要两个独立来源")
    classes = output / "baseline-classes"
    build_baseline(classes)
    rows = []
    thresholds = {}
    for group in groups:
        training = [case for case in cases if case.group != group]
        frame_model = fit(training, temporal=False)
        temporal_model = fit(training, temporal=True)
        # Choose cutoffs on inner training folds only. The outer group remains held out.
        frame_threshold = calibrate_threshold(training, temporal=False) if calibrated else THRESHOLD
        time_threshold = calibrate_threshold(training, temporal=True) if calibrated else THRESHOLD
        thresholds[group] = {"trained_frame": frame_threshold, "trained_temporal": time_threshold}
        for case in cases:
            if case.group != group:
                continue
            predictions = {
                "android_candidates": android_candidates(case, classes),
                "trained_frame": decode(frame_model.predict(case.features), case.edges, frame_threshold),
                "trained_temporal": decode(temporal_model.predict(case.features), case.edges, time_threshold),
            }
            rows.append({
                "id": case.metadata["id"], "group": group,
                "results": {key: {"clips": clips, **score(case.metadata["expected_ms"], clips)}
                            for key, clips in predictions.items()},
            })
    summary = {key: summarize([row["results"][key] for row in rows]) for key in rows[0]["results"]}
    model = fit(cases, temporal=True)
    threshold = calibrate_threshold(cases, temporal=True) if calibrated else THRESHOLD
    np.savez_compressed(output / "temporal-head.npz",
                        mean=model.mean, scale=model.scale, weights=model.weights, bias=model.bias,
                        sample_interval_ms=INTERVAL_MS, threshold=threshold, boundary_threshold=BOUNDARY_THRESHOLD)
    report = {"sampling_interval_ms": INTERVAL_MS, "groups": groups, "thresholds": thresholds,
              "export_threshold": threshold, "summary": summary, "cases": rows}
    if include_audit:
        audit_result = {}
        for metadata in audit:
            case = read_case(cache, sources[metadata["source"]], metadata)
            audit_result[metadata["id"]] = {}
            for variant, clips in [
                ("android_candidates", android_candidates(case, classes)),
                ("trained_temporal", decode(model.predict(case.features), case.edges, threshold)),
            ]:
                result = {"status": "matches_found" if clips else "no_match", "clips": clips}
                audit_result[metadata["id"]][variant] = {"output": result, "checks": evaluate(metadata, result)}
        report["partial_annotation_audit"] = audit_result
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=FEATURE_DIR)
    parser.add_argument("--output", type=Path, default=FEATURE_DIR.parent)
    parser.add_argument("--include-audit", action="store_true")
    parser.add_argument("--calibrate-threshold", action="store_true", help="在内部训练折选择阈值")
    parser.add_argument("--manifest", type=Path, help="按原片组划分的训练批次 JSON 或 JSONL")
    args = parser.parse_args()
    if args.manifest and args.include_audit:
        parser.error("外部批次与内置抽检应分别运行")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.manifest:
        report = run_batch(args.manifest, args.cache, args.output)
    else:
        report = run_pilot(args.cache, args.output, args.include_audit, args.calibrate_threshold)
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Learn contextual visual evidence and test an empty-search fallback for SceneSeek."""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmark.compare_interval_rescue import change_counts
from benchmark.compare_ranker_replay import load_case, write_evidence
from benchmark.temporal_features import load_manifest, query_cache_key
from benchmark.train_interval_prototype import assess, metrics
from benchmark.train_temporal import android_candidates, build_baseline, clips_from_intervals
from benchmark.youku_corpus import save_json

FALLBACK_CAP = 3
RNG_SEED = 414


def contextual_features(times, frames, query, sample_at):
    # Derive overlapping short windows at fixed offsets in time instead of fixed frame indices.
    centers = np.searchsorted(times, sample_at).clip(0, len(times) - 1)
    prev = np.maximum(centers - 1, 0)
    centers = np.where(np.abs(times[prev] - sample_at) < np.abs(times[centers] - sample_at), prev, centers)
    projection = np.random.default_rng(RNG_SEED).choice((-1, 1), (frames.shape[1], 12)).astype(np.float32)
    projection /= np.sqrt(frames.shape[1])
    projected = (frames * query) @ projection
    visual = frames @ projection
    similarities = frames @ query
    features = [projected[centers], similarities[centers, None]]
    for offset in (-4000, -2000, 2000, 4000):
        shifted = np.searchsorted(times, sample_at + offset).clip(0, len(times) - 1)
        before = np.maximum(shifted - 1, 0)
        shifted = np.where(np.abs(times[before] - sample_at - offset) < np.abs(times[shifted] - sample_at - offset),
                           before, shifted)
        features.extend((projected[shifted],
                         (similarities[shifted] - similarities[centers])[:, None],
                         np.linalg.norm(visual[shifted] - visual[centers], axis=1)[:, None]))
    features.append((similarities[centers] - np.quantile(similarities, .4))[:, None])
    return np.column_stack(features).astype(np.float32)


def read_inputs(cache, item):
    key = query_cache_key(item["query"])
    with np.load(cache / f"video-{item['source']}.npz", allow_pickle=False) as video, \
         np.load(cache / f"query-{key}.npz", allow_pickle=False) as query:
        return video["ms"], video["frames"], query["embedding"]


def training_rows(items, cache, multiplier):
    for item in items:
        times, frames, query = read_inputs(cache, item)
        target = np.zeros(len(times), dtype=np.float32)
        weights = np.zeros(len(times), dtype=np.float32)
        if item.get("annotation_complete"):
            weights.fill(1)
        for a, b in item.get("background_ms", []):
            weights[(times >= a) & (times < b)] = .35
        for a, b in item["expected_ms"]:
            actual = (times >= a) & (times < b)
            target[actual] = 1
            weights[actual] = 2
        mask = weights > 0
        if mask.any():
            yield (contextual_features(times, frames, query, times[mask]),
                   target[mask], multiplier * weights[mask] / weights.sum())


def sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -30, 30)))


def fit(items):
    x, y, importance = map(np.concatenate, zip(*items))
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .0001)
    x = (x - mean) / scale
    rng = np.random.default_rng(RNG_SEED)
    hidden = 24
    params = [rng.normal(0, .08, (x.shape[1], hidden)).astype(np.float32), np.zeros(hidden,dtype=np.float32),
              rng.normal(0, .1, hidden).astype(np.float32), np.zeros(1,dtype=np.float32)]
    momentum = [np.zeros_like(p) for p in params]
    square = [np.zeros_like(p) for p in params]
    step = 0
    for epoch in range(10):
        order = rng.permutation(len(y))
        loss = np.zeros(1, dtype=np.float64)
        for start in range(0, len(order), 768):
            indices = order[start:start+768]
            batch, target, weight = x[indices], y[indices], importance[indices]
            first, bias, head, out = params
            activation = np.tanh(batch @ first + bias)
            predicted = sigmoid(activation @ head + out)
            loss -= np.sum(weight * (target * np.log(predicted + 1e-8) + (1-target) * np.log(1-predicted + 1e-8)))
            d_out = (predicted - target) * weight / max(weight.sum(), .01)
            d_hidden = (d_out[:, None] * head) * (1 - activation ** 2)
            gradient = [batch.T @ d_hidden + .001*first, d_hidden.sum(axis=0),
                        activation.T @ d_out + .001*head, np.asarray([d_out.sum()])]
            step += 1
            for p,m,v,g in zip(params,momentum,square,gradient):
                m *= .9
                m += .1*g
                v *= .999
                v += .001*g*g
                p -= .002 * (m/(1-.9**step))/(np.sqrt(v/(1-.999**step)) + 1e-8)
        print(f"epoch={epoch+1} mean_weighted_bce={loss.item()/importance.sum():.4f}",flush=True)
    return [mean, scale, *params]


def predict(features, weights):
    mean, scale, first, bias, head, out = weights
    return sigmoid(np.tanh(((features - mean)/scale) @ first + bias) @ head + out)


def fallback(case, probabilities, threshold, confirmation):
    active = probabilities >= threshold
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    windows = [(a,b,float(probabilities[a:b].max())) for a,b in zip(edges[::2],edges[1::2])]
    allowed = sorted(windows, key=lambda item: (-item[2], item[0]))[:FALLBACK_CAP]
    return clips_from_intervals((int(case.edges[a]), int(case.edges[b]), peak < confirmation)
                                for a,b,peak in sorted(allowed))


def examples(manifest, cache, classes, spacing):
    rows = []
    evidence = classes / "short-evidence.bin"
    for item in load_manifest(manifest)[1]:
        case, interval, times, vectors, dense_scores = load_case(item, cache, classes, spacing_ms=spacing)
        write_evidence(evidence, times, vectors, dense_scores)
        original = android_candidates(case, classes, evidence, interval_ms=interval)
        _, _, query = read_inputs(cache, item)
        rows.append((case, original, contextual_features(times, vectors, query, case.times)))
    return rows


def pair_report(items, params, weights):
    baseline, updated = [], []
    empty_positive = 0
    for case, originals, features in items:
        original = assess(case, originals)
        edited = originals or fallback(case, predict(features, weights), *params)
        altered = assess(case, edited)
        baseline.append(original)
        updated.append(altered)
        empty_positive += not originals and bool(case.metadata["expected_ms"])
    out = {"baseline":metrics(baseline), "fallback":metrics(updated), "changes":change_counts(baseline,updated),
           "baseline_empty_positive_requests":empty_positive}
    return out


def calibrate(dev, negatives, weights):
    baseline = metrics([assess(case, clips) for case,clips,_ in dev])
    base_negative = metrics([assess(case, clips) for case,clips,_ in negatives])
    results = []
    for enter, confirm in product((.50,.60,.70,.80,.90), (.60,.70,.80,.90,.95)):
        if confirm < enter:
            continue
        val = pair_report(dev,(enter,confirm),weights)["fallback"]
        null = pair_report(negatives,(enter,confirm),weights)["fallback"]
        results.append({"settings":(enter,confirm),"dev":val,"negatives":null})
    eligible = [item for item in results if
                item["dev"]["unmatched_confirmed"] <= baseline["unmatched_confirmed"] + 2
                and item["negatives"]["verified_no_match_with_confirmed"]
                <= base_negative["verified_no_match_with_confirmed"]]
    if not eligible:
        return None, results
    chosen = max(eligible,key=lambda item:(item["dev"]["actual_confirmed_hits"],
                 -item["dev"]["unmatched_confirmed"], -item["dev"]["candidates_returned"]))
    return chosen, results


def save_weights(path, weights):
    with path.with_suffix(".part").open("wb") as stream:
        np.savez_compressed(stream, *weights)
    path.with_suffix(".part").replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    args = parser.parse_args()
    root = args.root
    part = root/"supplement"
    dataset = lambda manifest: load_manifest(manifest)[1]
    original = dataset(root/"train-culture.json") + dataset(root/"train-broad.json")
    extra = dataset(part/"train-verified.json")
    exclusions = [{r["group_id"] for r in items} for items in (original+extra,
                  dataset(root/"validation.json")+dataset(part/"dev-verified.json"),
                  dataset(root/"diagnosis-cases.json"),dataset(root/"public-external/cases.json"))]
    if any(a & b for i,a in enumerate(exclusions) for b in exclusions[i+1:]):
        raise ValueError("A source appears in multiple data splits")
    weights_file = root/"short-window-weights.npz"
    if not weights_file.exists():
        training=list(training_rows(original,root/"train-cpu",1)) + list(training_rows(extra,part/"features",12))
        print("fit", len(original),len(extra),sum(len(x) for x,_,_ in training),flush=True)
        weights=fit(training)
        save_weights(weights_file,weights)
    else:
        with np.load(weights_file,allow_pickle=False) as saved:
            weights=[saved[name] for name in saved.files]
    with TemporaryDirectory(prefix="scene-short-window-") as name:
        cls=Path(name)
        build_baseline(cls)
        dev=examples(root/"validation.json",root/"evidence",cls,500)
        extra_dev=examples(part/"dev-verified.json",part/"features",cls,2000)
        negatives=[item for item in extra_dev if not item[0].metadata["expected_ms"]]
        chosen, table=calibrate(dev,negatives,weights)
        report={"training_queries": len(original)+len(extra),
                "training_verified_no_match": sum(row.get("annotation_complete") and not row["expected_ms"] for row in extra),
                "candidate_budget_for_empty_queries": FALLBACK_CAP,"chosen":chosen,"calibration":table}
        if chosen is not None:
            params=chosen["settings"]
            print("parameters frozen",params,flush=True)
            for title,folder,manifest,cache,spacing in (
                ("known_chinese_regression",root,"diagnosis-cases.json","evidence",500),
                ("known_public_external",root/"public-external","cases.json","features",1000),
            ):
                cases=examples(folder/manifest,folder/cache,cls,spacing)
                report[title]={"all":pair_report(cases,params,weights)}
                by_category=defaultdict(list)
                for entry in cases:
                    by_category[entry[0].metadata["cohort"]].append(entry)
                report[title].update({name:pair_report(items,params,weights) for name,items in by_category.items()})
    save_json(root/"short-window-report.json",report)
    print("Training report saved",flush=True)


if __name__=="__main__":
    main()

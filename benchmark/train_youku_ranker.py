"""Fit a bounded-memory ranking head with within-video hard negatives from Youku."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3

import numpy as np

from benchmark.train_temporal import read_case
from benchmark.youku_corpus import save_json


def batches(db, split):
    for group, raw in db.execute("SELECT id, queries FROM videos WHERE split = ? ORDER BY id", (split,)):
        for query in json.loads(raw):
            yield {"group": group}, query


def in_spans(times, spans):
    mask = np.zeros(len(times), dtype=bool)
    for first, last in spans:
        mask |= (times >= first) & (times < last)
    return mask


def pair_statistics(db, cache):
    gram = cross = None
    examples = queries = 0
    for source, query in batches(db, "train"):
        case = read_case(cache / "train", source, query)
        positive = in_spans(case.times, query["expected_ms"])
        negative = in_spans(case.times, query["background_ms"]) & ~positive
        if not positive.any() or not negative.any():
            continue
        pos = np.flatnonzero(positive)
        neg = np.flatnonzero(negative)
        pos = pos[np.argsort(case.similarity[pos], kind="stable")[-4:]]
        neg = neg[np.argsort(case.similarity[neg], kind="stable")[-4:]]
        chosen = case.features[pos, None, :] - case.features[None, neg, :]
        pairs = chosen.reshape(-1, case.features.shape[1])
        gram_contribution = pairs.T @ pairs / len(pairs)
        cross_contribution = pairs.mean(axis=0)
        gram = gram_contribution if gram is None else gram + gram_contribution
        cross = cross_contribution if cross is None else cross + cross_contribution
        queries += 1
        examples += len(pairs)
        if queries % 10000 == 0:
            print(f"训练有效查询 {queries}，有标注的比较对 {examples}", flush=True)
    if gram is None:
        raise ValueError("训练批次没有同视频内的正例和弱负例")
    return gram / queries, cross / queries, queries, examples


def percentile(values):
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    # Give equal values the same rank instead of preferring a position in the video.
    rank = (np.searchsorted(ordered, ordered, side="left") + np.searchsorted(ordered, ordered, side="right") - 1)
    scores = np.empty(len(values), dtype=float)
    scores[order] = rank / (2 * max(1, len(values) - 1))
    return scores


def positions(values, times, minimum_gap):
    chosen = []
    for index in np.argsort(-values, kind="stable"):
        time = int(times[index])
        if all(abs(time - previous) >= minimum_gap for previous in chosen):
            chosen.append(time)
            if len(chosen) == 3:
                break
    return chosen


def evaluate(db, cache, split, methods, interval):
    results = {name: defaultdict(int) for name in methods}
    for source, query in batches(db, split):
        case = read_case(cache / split, source, query)
        references = query["expected_ms"]
        background = query["background_ms"]
        scores = percentile(case.similarity)
        observed = sum(in_spans(case.times, [(start, end)]).any() for start, end in references)
        for name, (weights, blend) in methods.items():
            ranking = scores if not blend else (1 - blend) * scores + blend * percentile(case.features @ weights)
            times = positions(ranking, case.times, 2 * interval)
            total = results[name]
            total["queries"] += 1
            total["events"] += len(references)
            total["events_with_sample"] += int(observed)
            total["top1_queries_hit"] += any(first <= times[0] < last for first, last in references)
            total["top3_queries_hit"] += any(first <= time < last for first, last in references for time in times)
            total["top3_events_hit"] += sum(any(first <= time < last for time in times) for first, last in references)
            total["top1_weak_background"] += any(first <= times[0] < last for first, last in background)
    if not results["baseline"]["queries"]:
        raise ValueError(f"{split} 批次为空")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--train-only", action="store_true", help="保存第一批的权重与训练统计，不读取校准集和测试集")
    args = parser.parse_args()
    root = args.root
    fingerprint = json.loads((root / "encoding.json").read_text())
    db = sqlite3.connect(root / "index.sqlite3")
    cache = root / "features"
    interval = fingerprint["sample_ms"]
    gram, cross, queries, examples = pair_statistics(db, cache)
    if args.train_only:
        weights = np.linalg.solve(gram + .01 * np.eye(len(cross)), cross)
        np.savez_compressed(root / "bootstrap-ranker.npz", weights=weights, sample_ms=interval)
        report = {"train_pair_queries": queries, "train_pairs": examples, "encoding": fingerprint}
        save_json(root / "bootstrap-ranker-report.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    methods = {"baseline": (None, 0.0)}
    for ridge in (.001, .01, .1):
        coef = np.linalg.solve(gram + ridge * np.eye(len(cross)), cross)
        for blend in (.25, .5, .75):
            methods[f"ridge={ridge};blend={blend}"] = (coef, blend)
    validation = evaluate(db, cache, "dev", methods, interval)
    selected = max(validation, key=lambda name: (validation[name]["top3_events_hit"],
                                                  validation[name]["top1_queries_hit"],
                                                  -validation[name]["top1_weak_background"],
                                                  name == "baseline"))
    test = evaluate(db, cache, "test", {"baseline": methods["baseline"], "selected": methods[selected]}, interval)
    weights, blend = methods[selected]
    report = {"train_pair_queries": queries, "train_pairs": examples, "validation": validation,
              "selected": selected, "test": test, "encoding": fingerprint,
              "scope": "frame retrieval; weak background labels are distinct descriptions; no-match and clip boundary require separate validation"}
    temporary = root / "ranker.pending.npz"
    np.savez_compressed(temporary, weights=weights if weights is not None else np.zeros(len(cross)),
                        blend=blend, sample_ms=interval)
    temporary.replace(root / "ranker.npz")
    save_json(root / "ranker-report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

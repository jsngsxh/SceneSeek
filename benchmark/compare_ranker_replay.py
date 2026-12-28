"""Compare matched CPU/GPU training on CPU replays of Android search."""

import argparse
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from benchmark.calibrate_sampling import nearest
from benchmark.run import score
from benchmark.temporal_features import load_manifest, query_cache_key
from benchmark.train_temporal import Case, android_candidates, build_baseline, temporal_features
from benchmark.train_youku_ranker import pair_statistics, percentile
from benchmark.youku_corpus import save_json


def fit(train, caches):
    parts = [load_manifest(path)[1] for path in train]
    rows = [item for part in parts for item in part]
    grouped = defaultdict(list)
    for item in rows:
        grouped[item["group_id"]].append(item)
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE videos (id TEXT PRIMARY KEY, split TEXT, queries TEXT)")
    db.executemany("INSERT INTO videos VALUES (?, 'train', ?)",
                   [(group, json.dumps(items)) for group, items in grouped.items()])
    backends = {}
    for name, cache in caches.items():
        workspace = cache.parent / f".training-view-{name}"
        cache_link = workspace / "train"
        workspace.mkdir(exist_ok=True)
        if not cache_link.exists():
            cache_link.symlink_to(cache.resolve())
        gram, cross, queries, pairs = pair_statistics(db, workspace)
        weights = np.linalg.solve(gram + .01 * np.eye(len(cross)), cross)
        backends[name] = {"weights": weights, "queries": queries, "pairs": pairs}
    return set(grouped), backends


@lru_cache(maxsize=512)
def sampling_plan(classes, duration):
    output = subprocess.check_output(["java", "-cp", str(classes), "app.sceneseek.TemporalBaseline",
                                      "--sampling-plan", str(duration)], text=True)
    lines = output.splitlines()
    return int(lines[0]), np.asarray(lines[1:], dtype=np.int64)


def load_case(item, cache, classes, *, spacing_ms=500):
    key = query_cache_key(item["query"])
    with np.load(cache / f'video-{item["source"]}.npz', allow_pickle=False) as video, \
            np.load(cache / f"query-{key}.npz", allow_pickle=False) as query:
        duration, dense_times = int(video["duration_ms"]), video["ms"]
        vectors, text = video["frames"], query["embedding"]
        spacing = int(str(video["signature"]).rsplit(":", 2)[1])
    if spacing != spacing_ms:
        raise ValueError(f"expected the {spacing_ms} ms CPU replay cache")
    interval, requested = sampling_plan(classes, duration)
    samples = vectors[nearest(dense_times, requested)]
    scores, features = temporal_features(samples, text)
    case = Case(item, item["group_id"], requested, duration, scores, features,
                np.r_[1.0, np.einsum("ij,ij->i", samples[:-1], samples[1:])])
    return case, interval, dense_times, vectors, vectors @ text


def write_evidence(path, times, vectors, scores):
    with path.open("wb") as stream:
        stream.write(struct.pack(">ii", *vectors.shape))
        times.astype(">i8").tofile(stream)
        scores.astype(">f4").tofile(stream)
        vectors.astype(">f4").tofile(stream)


def result_row(case, clips):
    expected = case.metadata["expected_ms"]
    complete = case.metadata.get("annotation_complete") is True
    correct = score(expected, clips)
    candidate = score(expected, [{**clip, "needs_review": False} for clip in clips])
    return {"id": case.metadata["id"], "category": case.metadata["category"], "complete": complete,
            "query": case.metadata["query"], "expected": expected, "clips": clips, "correct": correct,
            "sampled": sum(bool(((case.times >= start) & (case.times < end)).any()) for start, end in expected),
            "candidate": candidate, "touched": sum(any(min(end,c["end_ms"]) > max(start,c["start_ms"])
                                                      for c in clips) for start,end in expected)}


def summary(rows):
    counts = defaultdict(int)
    start_errors, end_errors = [], []
    for row in rows:
        expected, correct, candidate = row["expected"], row["correct"], row["candidate"]
        counts["queries"] += 1
        counts["events"] += len(expected)
        counts["sampled_events"] += row["sampled"]
        counts["confirmed_hits"] += correct["correct"]
        counts["unmatched_confirmed"] += correct["false_positives"]
        counts["needs_review"] += correct["needs_review"]
        counts["candidate_hits"] += candidate["correct"]
        counts["candidate_touched"] += row["touched"]
        if row["complete"]:
            counts["fully_reviewed_queries"] += 1
            counts["completely_correct"] += correct["missed"] == 0 and correct["false_positives"] == 0
            counts["completely_correct_visible"] += correct["missed"] == 0 and candidate["false_positives"] == 0
            counts["no_match_queries"] += not expected
            counts["no_match_with_confirmation"] += not expected and correct["false_positives"] > 0
            counts["no_match_with_any_clip"] += not expected and bool(row["clips"])
        counts["multiple_queries"] += len(expected) > 1
        counts["all_multiple_events_confirmed"] += len(expected) > 1 and correct["missed"] == 0
        for match in correct["matches"]:
            start_errors.append(abs(match["start_error_ms"]))
            end_errors.append(abs(match["end_error_ms"]))
    counts["start_mae_ms"] = round(float(np.mean(start_errors))) if start_errors else None
    counts["end_mae_ms"] = round(float(np.mean(end_errors))) if end_errors else None
    return dict(counts)


def by_category(results):
    return {name: {category: summary([row for row in rows if row["category"] == category])
                   for category in sorted({row["category"] for row in rows})}
            for name, rows in results.items()}


def run(rows, cache, classes, options):
    result = {name: [] for name in options}
    path = classes / "evidence.bin"
    for number, item in enumerate(rows, 1):
        case, interval, times, vectors, raw_dense = load_case(item, cache, classes)
        base_clips = None
        for name, (weights, blend, gate) in options.items():
            if gate:
                # Check confidence without moving the original candidate boundaries.
                rank = percentile(case.features @ weights)
                clips = []
                for clip in base_clips:
                    mask = (case.times >= clip["start_ms"]) & (case.times < clip["end_ms"])
                    pending = clip["needs_review"]
                    if mask.any():
                        peak = float(rank[mask].max())
                        pending = peak < (0.90 if pending else 0.65)
                    clips.append({**clip, "needs_review": pending})
                result[name].append(result_row(case, clips))
                continue
            if blend:
                # Change rank while preserving the original distribution used by locator thresholds.
                rank = (1 - blend) * percentile(case.similarity) + blend * percentile(case.features @ weights)
                order = np.argsort(rank, kind="stable")
                adjusted = np.empty_like(case.similarity)
                adjusted[order] = np.sort(case.similarity, kind="stable")
                delta = np.interp(times, case.times, adjusted - case.similarity)
                write_evidence(path, times, vectors, raw_dense + delta)
                altered_case = replace(case, similarity=adjusted)
            else:
                write_evidence(path, times, vectors, raw_dense)
                altered_case = case
            clips = android_candidates(altered_case, classes, path, interval_ms=interval)
            if name == "baseline":
                base_clips = clips
            result[name].append(result_row(case, clips))
        if number % 20 == 0 or number == len(rows):
            print(f"Replayed {number}/{len(rows)} with {len(options)} methods", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--phase", choices=("culture", "broad"), required=True)
    parser.add_argument("--dev-only", action="store_true")
    args = parser.parse_args()
    root = args.root
    training = [root / "train-culture.json"]
    if args.phase == "broad":
        training.append(root / "train-broad.json")
    groups, models = fit(training, {backend:root/f"train-{backend}" for backend in ("cpu","gpu")})
    saved = root.parent / "work"
    with sqlite3.connect(saved / "index.sqlite3") as database:
        full_groups = {f"youku-{row[0]}" for row in database.execute("SELECT id FROM videos WHERE split = 'train'")}
        gram, cross, queries, pairs = pair_statistics(database, saved / "features")
        models["cpu-all-saved"] = {"weights": np.linalg.solve(gram + .01 * np.eye(len(cross)), cross),
                                   "queries": queries, "pairs": pairs, "videos": len(full_groups)}
    _, official = load_manifest(root/"official-heldout.json")
    reviewed = [] if args.dev_only else load_manifest(root/"reviewed.json")[1]
    _, development = load_manifest(root / "validation.json")
    earlier = json.loads((root.parent / "outputs/SceneSeek-Youku-Pilot-report.json").read_text())
    prior_groups = {row["group"] for row in earlier["cases"]}
    with sqlite3.connect(root.parent / "probes/cpu/index.sqlite3") as database:
        prior_groups.update(f"youku-{row[0]}" for row in database.execute("SELECT id FROM videos"))
    test = [row for row in official if row["group_id"] not in prior_groups]
    official_splits = [{r["group_id"] for r in split} for split in (development,test,reviewed)]
    if any((groups | full_groups) & used for used in official_splits) or any(
            official_splits[a] & official_splits[b] for a,b in ((0,1),(0,2),(1,2))):
        raise ValueError("A source video appears in multiple splits")
    options = {"baseline": (None, 0, False)}
    for name, model in models.items():
        for blend in (.25,.5,.75):
            options[f"{name}-{blend}"] = (model["weights"],blend,False)
        options[f"{name}-gate"] = (model["weights"],0,True)
    with TemporaryDirectory(prefix="dec04-jvm-") as temp:
        classes = Path(temp)
        build_baseline(classes)
        dev_rows = run(development,root/"evidence",classes,options)
        metrics={name:summary(rows) for name,rows in dev_rows.items()}
        baseline = metrics["baseline"]
        selection = {"baseline":options["baseline"]}
        for backend in models:
            names=[name for name in metrics if name.rsplit("-",1)[0] == backend
                   and metrics[name]["unmatched_confirmed"] <= baseline["unmatched_confirmed"] + 2]
            if names:
                best=max(names,key=lambda name:(metrics[name]["confirmed_hits"], -metrics[name]["unmatched_confirmed"],
                                                -options[name][1]))
                if (metrics[best]["confirmed_hits"], -metrics[best]["unmatched_confirmed"]) > (
                        baseline["confirmed_hits"], -baseline["unmatched_confirmed"]):
                    selection[best]=options[best]
        # Keep the top calibrated blend for each route visible on the frozen set, including negative results.
        finalists = {"baseline": options["baseline"]}
        for backend in models:
            chosen = next((name for name in selection if name.rsplit("-",1)[0] == backend), None)
            if chosen is None:
                chosen = max((name for name in metrics if name.rsplit("-",1)[0] == backend),
                             key=lambda name:(metrics[name]["confirmed_hits"] - metrics[name]["unmatched_confirmed"],
                                              -options[name][1]))
            finalists[chosen] = options[chosen]
        test_rows={} if args.dev_only else run(test,root/"evidence",classes,finalists)
        reviewed_rows={} if not reviewed else run(reviewed,root/"evidence",classes,finalists)
    for name,(weights,blend,gate) in finalists.items():
        if weights is not None:
            np.savez_compressed(root/f"replay-model-{args.phase}-{name}.npz",weights=weights,blend=blend,gate=gate)
    result={"phase":args.phase,"train_videos":len(groups),
            "models":{name:{key:value for key,value in model.items() if key!="weights"} for name,model in models.items()},
            "promising_on_dev":list(selection),"dev":metrics,
            "official_test":{name:summary(rows) for name,rows in test_rows.items()},
            "reviewed_regression":{name:summary(rows) for name,rows in reviewed_rows.items()},
            "official_test_by_category":by_category(test_rows),
            "scope":"Android sampling and JVM final boundaries on nearest 500ms CPU frames; no phone timing. Official test annotations are partial."}
    save_json(root/f"replay-{args.phase}.json",result)
    if test_rows:
        save_json(root/f"replay-{args.phase}-detailed.json",{"official":test_rows,"reviewed":reviewed_rows})
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()

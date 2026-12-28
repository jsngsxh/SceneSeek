"""Evaluate a frozen rescue policy on fully reviewed native-Chinese submissions."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from benchmark.compare_interval_rescue import change_counts, rescue
from benchmark.compare_ranker_replay import load_case
from benchmark.diagnose_windows import audit
from benchmark.temporal_features import load_manifest
from benchmark.train_interval_prototype import assess, interval_case, metrics
from benchmark.train_temporal import Model, build_baseline
from benchmark.youku_corpus import save_json


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def preflight(path, excluded):
    sources, rows = load_manifest(path)
    fingerprints = {}
    for source_id, source in sources.items():
        fingerprint = sha256(Path(source["path"]))
        if fingerprint in excluded:
            raise ValueError("Previously used video appears in the blind set")
        if fingerprint in fingerprints.values():
            raise ValueError("Duplicate video bytes in the blind set")
        fingerprints[source_id] = fingerprint
    subgroups = Counter()
    for row in rows:
        if not re.search(r"[\u3400-\u9fff]", row["query"]) or row.get("query_original_language"):
            raise ValueError(f"Expected a native Chinese query: {row['id']}")
        if not row.get("consent_at") or row.get("video_id") != fingerprints[row["source"]]:
            raise ValueError(f"Expected an approved platform export with matching video hash: {row['id']}")
        ranges = row["expected_ms"]
        if row.get("answer") != ("segments" if ranges else "none"):
            raise ValueError(f"Expected a complete segments or no-match annotation: {row['id']}")
        if any(end > row["duration_ms"] for _, end in ranges):
            raise ValueError(f"Expected intervals within source duration: {row['id']}")
        subgroups["multiple" if len(ranges) > 1 else "single" if ranges else "empty"] += 1
        row["annotation_complete"] = True
        row.setdefault("category", "native-chinese")
    if (len(rows) < 120 or len(sources) < 30 or subgroups["multiple"] < 20 or subgroups["empty"] < 20):
        raise ValueError(f"Blind batch too small: {len(sources)} videos, {len(rows)} requests, {dict(subgroups)}")
    return rows, subgroups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--excluded", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    freeze = json.loads(args.freeze.read_text())
    weights = args.freeze.parent / freeze["weights"]
    if sha256(weights) != freeze["weights_sha256"]:
        raise ValueError("Frozen weight digest changed")
    excluded = set(json.loads(args.excluded.read_text()))
    cases, strata = preflight(args.manifest, excluded)
    if args.preflight_only:
        print(json.dumps({"queries": len(cases), "strata": strata}, ensure_ascii=False))
        return
    if args.cache is None or args.output is None:
        parser.error("use --cache and --output to score the frozen models")
    if args.output.exists():
        raise ValueError("A report already exists for this destination")
    with np.load(weights, allow_pickle=False) as saved:
        model = Model(*(saved[name] for name in ("mean", "scale", "weights", "bias")))
    old, new = [], []
    with TemporaryDirectory(prefix="scene-blind-") as temp:
        classes = Path(temp)
        build_baseline(classes)
        for row in cases:
            original = audit(row, args.cache, classes)
            case, *_ = load_case(row, args.cache, classes)
            scores = model.predict(interval_case(case).features)
            edited = rescue(case, original["clips"], scores, *freeze["settings"])
            if len(edited) > len(original["clips"]):
                raise ValueError("Candidate budget changed")
            old.append(original)
            new.append(assess(case, edited))
    base, candidate = metrics(old), metrics(new)
    gain = candidate["all_requests_correct"] - base["all_requests_correct"]
    gate = {
        "full_request_gain_at_least_10pp": 10 * gain >= len(cases),
        "multi_no_regression": candidate["all_multiple_confirmed"] >= base["all_multiple_confirmed"],
        "no_match_no_regression": candidate["verified_no_match_with_confirmed"] <= base["verified_no_match_with_confirmed"],
    }
    report = {"frozen_weights_sha256": freeze["weights_sha256"], "settings": freeze["settings"],
              "manifest_sha256": sha256(args.manifest), "strata": strata, "baseline": base, "new": candidate,
              "changes": change_counts(old, new), "quality_gate": gate,
              "passes_replay_quality": all(gate.values()), "phone_measurement": "pending"}
    save_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()

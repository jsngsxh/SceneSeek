"""Replay a frozen policy on independent translated public annotations."""

import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmark.compare_interval_rescue import change_counts, rescue
from benchmark.compare_ranker_replay import load_case, write_evidence
from benchmark.temporal_features import load_manifest
from benchmark.train_interval_prototype import assess, interval_case, metrics
from benchmark.train_temporal import Model, android_candidates, build_baseline
from benchmark.youku_corpus import save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    _, cases = load_manifest(root / "cases.json")
    freeze = json.loads((root / "freeze.json").read_text())
    weights = root / freeze["weights"]
    with weights.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != freeze["weights_sha256"]:
            raise ValueError("Frozen model checksum mismatch")
    with np.load(weights, allow_pickle=False) as stored:
        model = Model(*(stored[key] for key in ("mean", "scale", "weights", "bias")))
    groups = defaultdict(lambda: ([], []))
    details = []
    with TemporaryDirectory(prefix="scene-public-replay-") as temp:
        classes = Path(temp)
        build_baseline(classes)
        dense_file = classes / "boundary.bin"
        for item in cases:
            case, interval, times, vectors, dense_scores = load_case(item, root / "features", classes, spacing_ms=1000)
            write_evidence(dense_file, times, vectors, dense_scores)
            old = android_candidates(case, classes, dense_file, interval_ms=interval)
            probability = model.predict(interval_case(case).features)
            new = rescue(case, old, probability, *freeze["settings"])
            if len(new) > len(old):
                raise ValueError("Candidate budget changed")
            pair = assess(case, old), assess(case, new)
            for bucket in ("all", item["cohort"]):
                groups[bucket][0].append(pair[0])
                groups[bucket][1].append(pair[1])
            details.append({"id": item["id"], "query": item["query"], "original": item["query_original"],
                            "expected": item["expected_ms"], "baseline": pair[0], "rescue": pair[1]})
    result = {
        "protocol": "Frozen public external comparison, human-corrected translations, adaptive Android scan and JVM boundaries "
                    "on matching 1000ms CPU evidence. Public positives use publisher windows; unmapped confirmations there "
                    "are not verified errors. Phone speed and the native-Chinese release gate are not measured.",
        "settings": freeze["settings"], "freeze_sha256": freeze["weights_sha256"],
        "selection_validation": json.loads((root / "selection-validation.json").read_text()),
        "results": {key: {"baseline": metrics(old), "rescue": metrics(new), "changes": change_counts(old, new)}
                    for key, (old, new) in groups.items()},
        "details": details,
    }
    save_json(args.output, result)
    print(json.dumps(result["results"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

"""Run a preselected short-window prototype on previously unused public sources."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmark.temporal_features import load_manifest
from benchmark.train_short_window import build_baseline, examples, pair_report
from benchmark.youku_corpus import save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    validation = json.loads((root / "short-window-report.json").read_text())
    if validation["chosen"] is None:
        save_json(root/"short-novel/report.json", {"status":"no_calibration_candidate"})
        return
    params = validation["chosen"]["settings"]
    novel = root / "short-novel"
    groups = {row["group_id"] for row in load_manifest(novel / "cases.json")[1]}
    known = {row["group_id"] for folder, name in (
        (root,"train-culture.json"),(root,"train-broad.json"),(root,"validation.json"),(root,"diagnosis-cases.json"),
        (root/"public-external","cases.json"),(root/"supplement","train-verified.json"),
        (root/"supplement","dev-verified.json")) for row in load_manifest(folder/name)[1]}
    if groups & known:
        raise ValueError("Previously used sources entered the novel comparison")
    weight_file = root/"short-window-weights.npz"
    with np.load(weight_file,allow_pickle=False) as saved:
        weights=[saved[name] for name in saved.files]
    with weight_file.open("rb") as stream:
        digest=file_digest(stream,"sha256").hexdigest()
    with TemporaryDirectory(prefix="scene-novel-window-") as name:
        classes=Path(name)
        build_baseline(classes)
        all_cases=examples(novel/"cases.json",novel/"features",classes,1000)
    stats={"all":pair_report(all_cases,params,weights)}
    for cohort in ("qvm2-multi","moment-untruth-none"):
        stats[cohort]=pair_report([entry for entry in all_cases if entry[0].metadata["cohort"]==cohort],params,weights)
    save_json(novel/"report.json", {"status":"evaluated","parameters":params,"checkpoint_sha256":digest,
                                   "selection":json.loads((novel/"selection-validation.json").read_text()),
                                   "results":stats})


if __name__=="__main__":
    main()

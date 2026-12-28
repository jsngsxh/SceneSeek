"""Check shard resume, holdout isolation, and frame feature IDs without a dataset download."""

from hashlib import sha256
import json
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from benchmark.temporal_features import load_manifest, query_cache_key
from benchmark.train_youku_ranker import evaluate, pair_statistics
from benchmark.youku_corpus import process


class CorpusTests(unittest.TestCase):
    def test_resume_and_train(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "fixture"
            source.mkdir()
            media = Path(__file__).with_name("media") / "fixture.mp4"
            for ident in ("a", "b", "c", "hold", "archived"):
                with ZipFile(source / f"{ident}.zip", "w") as archive:
                    archive.write(media, arcname=f"nested/{ident}.mp4")
            shutil.copyfile(media, source / "hold.mp4")
            labels = {"2.0-10.0": "倒咖啡", "15.0-25.0": "拿起蓝色杯子"}
            (source / "annotations.json").write_text(json.dumps({key: labels for key in ("a", "b", "c", "hold")}))
            (source / "grounding.json").write_text(json.dumps({"hold": labels, "archived": labels}))
            (source / "model").write_bytes(b"test model")

            def asset(path, split):
                file = source / Path(path).name
                return {"path": path, "split": split, "category": "Life", "bytes": file.stat().st_size,
                        "sha256": sha256(file.read_bytes()).hexdigest()}

            plan = {"items": [asset("train/a.zip", "train"), asset("train/b.zip", "train"),
                              asset("val/c.zip", "dev"), asset("train/hold.zip", "train"),
                              asset("val/archived.zip", "dev"), asset("test/hold.mp4", "test")]}

            def fetch(remote, target):
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source / Path(remote).name, target)

            def encode(_directory, _model, cache, _include, manifest, _workers, _delegate, interval):
                cache.mkdir(parents=True, exist_ok=True)
                videos, queries = load_manifest(manifest)
                for key in videos:
                    times = np.arange(0, 54000, interval)
                    frames = np.tile([[.6, .8], [.8, .6]], (len(times) // 2 + 1, 1))[:len(times)]
                    np.savez(cache / f"video-{key}.npz", ms=times, frames=frames, duration_ms=54000)
                for query in queries:
                    key = query_cache_key(query["query"])
                    np.savez(cache / f"query-{key}.npz", embedding=[1., 0.])

            args = SimpleNamespace(sample_ms=2000, vision_delegate="cpu", model=source / "model", workers=1,
                                   max_videos=1, splits=["train", "dev", "test"], categories=["Life"],
                                   batch_size=1, keep_archives=False)
            run = root / "run"
            run.mkdir()
            with patch("benchmark.youku_corpus.download", fetch), patch("benchmark.youku_corpus.extract", encode):
                process(run, plan, args)
                args.max_videos = None
                process(run, plan, args)
                process(run, plan, args)
            with sqlite3.connect(run / "index.sqlite3") as db:
                self.assertEqual(db.execute("SELECT id, split FROM videos ORDER BY id").fetchall(),
                                 [("a", "train"), ("archived", "test"), ("b", "train"), ("c", "dev"), ("hold", "test")])
                gram, cross, count, pairs = pair_statistics(db, run / "features")
                coefficients = np.linalg.solve(gram + .1 * np.eye(len(cross)), cross)
                metrics = evaluate(db, run / "features", "test",
                                   {"baseline": (None, 0), "selected": (coefficients, .5)}, 2000)
                self.assertEqual(count, 4)
                self.assertGreater(pairs, 0)
                self.assertEqual(metrics["baseline"]["queries"], 4)


if __name__ == "__main__":
    unittest.main()

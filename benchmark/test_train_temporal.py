from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from benchmark.temporal_features import load_cases
from benchmark.train_temporal import (Case, android_candidates, build_baseline, decode, fit, split_cases,
                                      supervision, targets, temporal_features)


class TemporalTrainingTests(unittest.TestCase):
    def test_derivative_video_stays_with_source_group(self):
        sources, full, audit = load_cases()
        self.assertEqual(sources["animation"]["group"], sources["espresso"]["group"])
        self.assertTrue({case["source"] for case in full}.isdisjoint(case["source"] for case in audit))

    def test_visible_runs_keep_distinct_boundaries_and_no_match(self):
        scores = np.array([[0.2], [0.9], [0.2], [0.95], [0.2]])
        edges = np.array([0, 500, 1500, 2500, 3500, 5000])
        clips = decode(scores, edges)
        self.assertEqual([(500, 1500), (2500, 3500)], [(clip["start_ms"], clip["end_ms"]) for clip in clips])
        self.assertEqual([], decode(np.zeros_like(scores), edges))

    def test_train_learns_context_that_frame_similarity_lacks(self):
        times = np.arange(16) * 1000
        features = np.zeros((16, 6))
        features[5:9, 3] = 3
        case = Case({"expected_ms": [[5000, 9000]]}, "test", times, 16000, features[:, 0], features)
        model = fit([case], temporal=True)
        output = model.predict(case.features)[:, 0]
        self.assertGreater(output[5:9].mean(), output[:5].mean() + 0.3)
        self.assertEqual([4, 1, 1], targets(case).sum(axis=0).tolist())

    def test_android_locator_runs_on_shared_candidates(self):
        direction = np.array([1, 0], dtype=np.float32)
        frames = np.array([[0.58, 0.8], [0.82, 0.5], [0.83, 0.5], [0.56, 0.8]], dtype=np.float32)
        scores, features = temporal_features(frames, direction)
        case = Case({"query": "场景"}, "test", np.arange(4) * 1000, 4000, scores, features)
        with TemporaryDirectory() as directory:
            classes = Path(directory)
            build_baseline(classes)
            result = android_candidates(case, classes)
        self.assertEqual([(500, 2500)], [(clip["start_ms"], clip["end_ms"]) for clip in result])

    def test_android_batch_baseline_detects_scene_changes(self):
        scores = np.array([.61, .80, .79, .64, .732, .731, .699, .698, .756, .64, .63, .62])
        adjacent = np.array([1, .6, 1, .6, .6, 1, .6, 1, .6, .6, 1, 1])
        times = np.arange(len(scores)) * 1000 + 500
        case = Case({"query": "讲课"}, "scene", times, 12000, scores, np.zeros((len(times), 3)), adjacent)
        with TemporaryDirectory() as directory:
            classes = Path(directory)
            build_baseline(classes)
            confirmed = [clip for clip in android_candidates(case, classes) if not clip["needs_review"]]
        self.assertEqual([(1000, 3000), (8000, 9000)],
                         [(clip["start_ms"], clip["end_ms"]) for clip in confirmed])

    def test_unlabelled_frames_are_ignored_for_partial_annotations(self):
        metadata = {"expected_ms": [[1000, 3000]], "annotation_complete": False,
                    "background_ms": [[4000, 5000]]}
        times = np.arange(5) * 1000
        case = Case(metadata, "test", times, 5000, np.zeros(5), np.zeros((5, 3)))
        weights = supervision(case, targets(case))
        np.testing.assert_array_equal(weights[:, 0], [0, 1, 1, 0, 0.25])

    def test_explicit_split_rejects_group_leakage(self):
        split_groups = (("train", "same"), ("dev", "same"), ("test", "other"), ("train", "third"))
        cases = [Case({"split": split}, group, np.arange(1), 1000, np.zeros(1), np.zeros((1, 3)))
                 for split, group in split_groups]
        with self.assertRaisesRegex(ValueError, "同一原片组"):
            split_cases(cases)


if __name__ == "__main__":
    unittest.main()

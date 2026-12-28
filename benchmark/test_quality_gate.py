import json
from pathlib import Path
import unittest

from benchmark.quality_gate import evaluate
from benchmark.rim_crossing import BallObservation, crossing_time
from sceneseek.scene_presence import build_clips


CASES = {
    case["id"]: case
    for case in json.loads(Path(__file__).with_name("quality_cases.json").read_text(encoding="utf-8"))
}


def result(*clips):
    return {
        "status": "matches_found" if clips else "no_match",
        "clips": [{"start_ms": start, "end_ms": end, "needs_review": review}
                  for start, end, review in clips],
    }


class QualityRegressionTests(unittest.TestCase):
    def test_short_scoring_clips_pass_and_long_basketball_clips_fail(self):
        basket = CASES["basketball"]
        self.assertTrue(evaluate(basket, result((16_000, 18_000, False), (73_500, 75_500, False)))["passed"])
        self.assertFalse(evaluate(basket, result((7_000, 28_000, False), (70_000, 84_000, False)))["passed"])
        self.assertFalse(evaluate(basket, result((16_000, 18_000, True), (73_500, 75_500, False)))["passed"])
        self.assertFalse(evaluate(basket, result())["passed"])

    def test_animation_checks_both_edges(self):
        animation = CASES["animation"]
        self.assertTrue(evaluate(animation, result((11_954, 28_984, False)))["passed"])
        self.assertFalse(evaluate(animation, result((9_000, 29_000, False)))["passed"])
        self.assertFalse(evaluate(animation, result((12_000, 27_000, False)))["passed"])

    def test_visibility_clips_do_not_bridge_negative_and_uncertain_frames(self):
        clips = build_clips([(0, "no"), (1000, "yes"), (2000, "no"),
                             (3000, "uncertain"), (4000, "yes"), (5000, "yes")], 6000)
        self.assertEqual([(500, 1500, False), (2500, 3500, True), (3500, 6000, False)],
                         [(clip["start_ms"], clip["end_ms"], clip["needs_review"]) for clip in clips])

    def test_crossing_requires_evidence_on_both_sides_of_the_same_rim(self):
        above = BallObservation(16_967, 472, 94, 28, 437, 151, 64, 1)
        below = BallObservation(17_235, 430, 172, 40, 437, 151, 64, 1)
        self.assertIsNotNone(crossing_time(above, below))
        side = BallObservation(17_235, 525, 172, 40, 437, 151, 64, 1)
        self.assertIsNone(crossing_time(above, side))
        cut = BallObservation(17_235, 430, 172, 40, 437, 151, 64, 2)
        self.assertIsNone(crossing_time(above, cut))
        self.assertIsNone(crossing_time(below, above))


if __name__ == "__main__":
    unittest.main()

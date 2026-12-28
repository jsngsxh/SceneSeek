import unittest

from benchmark.person_action_probe import Box, Observation, pose_windows
from benchmark.person_action_review import has_floor_motion, pose_cycle, track_box


class PersonActionReviewChecks(unittest.TestCase):
    def joints(self, times_and_angles, torso_y=0.36):
        return [Observation(time_ms, Box(10, 20, 60, 64), 0.8, 0.6, torso_y, angle, True, 165.0)
                for time_ms, angle in times_and_angles]

    def test_requires_bending_then_recovery_on_the_same_track(self):
        points = self.joints([(0, 166), (400, 102), (800, 160)])
        self.assertEqual(pose_cycle(points), (0, 800))
        self.assertIsNone(pose_cycle(points[1:]))
        points[0].knee_angle = 110
        self.assertIsNone(pose_cycle(points))
        self.assertIsNone(pose_cycle(self.joints([(0, 166), (400, 102), (800, 160)], torso_y=0.95)))
        self.assertIsNone(pose_cycle(self.joints([(0, 166), (2_000, 102), (4_000, 160)])))

    def test_track_crop_interpolates_in_source_time(self):
        track = [{"ms": 100, "box": [10, 10, 20, 30]}, {"ms": 500, "box": [30, 30, 50, 60]}]
        self.assertEqual(track_box(track, 300), Box(20, 20, 35, 45))
        self.assertEqual(track_box(track, 600), Box(30, 30, 50, 60))

    def test_visual_fallback_requires_visible_low_position_and_arm_motion(self):
        points = self.joints([(0, 160), (500, 120)])
        for point in points:
            point.body_y, point.hand_drop = 0.35, 0.25
        self.assertTrue(has_floor_motion(points))
        points[1].body_y = 0.84
        self.assertFalse(has_floor_motion(points))
        points[1].body_y, points[0].hand_drop = 0.35, 0.03
        self.assertFalse(has_floor_motion(points))

    def test_adaptive_scan_uses_tracked_drop_to_propose_local_review(self):
        def observation(time, box):
            return Observation(time, Box(*box), 0.8, 0.7)

        standing = observation(250, (10, 10, 80, 110))
        lowered = observation(1_250, (9, 37, 81, 110))
        floor = observation(2_250, (3, 56, 88, 109))
        result = pose_windows([[standing, lowered, floor]], 3_000, require_dark=True, adaptive=True)
        self.assertEqual([item["observed_ms"] for item in result], [[1_250, 2_250]])
        self.assertTrue(result[0]["has_unclipped_box"])
        lowered.clipped = floor.clipped = True
        result = pose_windows([[standing, lowered, floor]], 3_000, adaptive=True)
        self.assertFalse(result[0]["has_unclipped_box"])
        camera_pan = observation(1_250, (100, 37, 172, 110))
        self.assertEqual(pose_windows([[standing, camera_pan]], 3_000, adaptive=True), [])


if __name__ == "__main__":
    unittest.main()

package app.sceneseek;

import java.util.List;

/** Small JVM regression checks for search boundaries; no Android device or model is needed. */
public final class OfflineTimelineChecks {
    public static void main(String[] args) throws Exception {
        ClipBoundary.Evidence animation = time -> {
            if (time == 16_250) {
                return ClipBoundary.Support.UNCERTAIN;
            }
            return time >= 12_000 && time < 29_000 ? ClipBoundary.Support.MATCH : ClipBoundary.Support.MISS;
        };
        long start = ClipBoundary.extend(17_500, 0, 43_000, true, animation);
        long end = ClipBoundary.extend(23_750, 0, 42_999, false, animation);
        near(start, 12_000, 125);
        near(end, 29_000, 125);
        ClipBoundary.Bounds animated = ClipBoundary.refine(17_500, 23_750, 0, 43_000, animation, animation);
        near(animated.startMs(), start, 0);
        near(animated.endMs(), end, 0);
        ClipBoundary.Evidence none = time -> ClipBoundary.Support.MISS;
        ClipBoundary.Bounds atCut = ClipBoundary.refine(18_000, 18_000, 18_000, 18_120, none, none);
        near(atCut.startMs(), 18_000, 0);
        near(atCut.endMs(), 18_120, 0);

        // Separate neighbors with a partition even when their appearances are similar.
        ClipBoundary.Evidence allMatch = time -> ClipBoundary.Support.MATCH;
        ClipBoundary.Bounds left = new ClipBoundary.Bounds(0, 10_000);
        ClipBoundary.Bounds right = new ClipBoundary.Bounds(11_000, 21_000);
        if (!ClipBoundary.canJoin(left, right, allMatch)
                || ClipBoundary.canJoin(left, right, time -> time == 10_500
                        ? ClipBoundary.Support.MISS : ClipBoundary.Support.MATCH)
                || ClipBoundary.canJoin(left, new ClipBoundary.Bounds(12_000, 22_000), allMatch)
                || ClipBoundary.canJoin(left, new ClipBoundary.Bounds(11_000, 12_000), allMatch)) {
            throw new AssertionError("Join only sustained clips with a supported short gap");
        }
        near(ClipBoundary.extend(14_000, 11_000, 18_000, true, allMatch), 11_000, 0);
        near(ClipBoundary.extend(15_000, 11_000, 18_000, false, allMatch), 18_000, 0);
        near(ClipBoundary.extend(5_000, 0, 45_000, false, allMatch), 17_500, 0);

        long[] times = {1_250, 3_750, 6_250, 8_750, 11_250, 13_750, 16_250};
        List<OfflineTimeline.Range> matches = OfflineTimeline.locate(times,
                new double[] {0.62, 0.75, 0.73, 0.63, 0.62, 0.74, 0.62}, 2_500, true);
        if (matches.size() != 2) {
            throw new AssertionError("Expected separate occurrences, found " + matches.size());
        }
        near(matches.get(0).firstMatchMs, 3_750, 0);
        near(matches.get(1).firstMatchMs, 13_750, 0);
        List<OfflineTimeline.Range> noMatch = OfflineTimeline.locate(times,
                new double[] {0.62, 0.65, 0.67, 0.66, 0.63, 0.65, 0.64}, 2_500, false);
        if (!noMatch.isEmpty()) {
            throw new AssertionError("Low scores must not produce a clip");
        }
        List<OfflineTimeline.Range> longScene = OfflineTimeline.locate(
                new long[] {1_250, 3_750, 6_250, 8_750, 11_250, 13_750, 16_250, 18_750, 21_250, 23_750},
                new double[] {0.61, 0.62, 0.61, 0.64, 0.692, 0.713, 0.716, 0.715, 0.713, 0.62}, 2_500, false);
        if (longScene.size() != 1) {
            throw new AssertionError("A long matching scene must not inflate the background threshold");
        }
        near(longScene.get(0).firstMatchMs, 13_750, 0);
        List<OfflineTimeline.Range> shortAction = OfflineTimeline.locate(
                new long[] {500, 1500, 2500, 3500, 4500},
                new double[] {0.61, 0.62, 0.707, 0.61, 0.63}, 1_000, false);
        if (shortAction.size() != 1 || !shortAction.get(0).needsReview) {
            throw new AssertionError("A brief strong hit should be returned for review with dense sampling");
        }
        near(shortAction.get(0).firstMatchMs, 2_500, 0);

        long[] shotTimes = {500, 1500, 2500, 3500, 4500, 5500, 6500, 7500, 8500, 9500, 10_500, 11_500};
        List<OfflineTimeline.Range> separateShots = OfflineTimeline.locate(shotTimes,
                new double[] {0.61, 0.80, 0.79, 0.64, 0.732, 0.731, 0.699, 0.698, 0.756, 0.64, 0.63, 0.62},
                new boolean[] {false, true, false, true, true, false, true, false, true, true, false, false},
                1_000, false);
        List<OfflineTimeline.Range> confident = separateShots.stream()
                .filter(range -> !range.needsReview).toList();
        if (confident.size() != 2
                || separateShots.stream().noneMatch(range -> range.firstMatchMs == 4_500 && range.needsReview)) {
            throw new AssertionError("A weak, different shot should not bury or confirm a short match");
        }
        near(confident.get(0).lastMatchMs, 2_500, 0);
        near(confident.get(1).firstMatchMs, 8_500, 0);
        near(confident.get(1).lastMatchMs, 8_500, 0);

        List<OfflineTimeline.Range> angleChange = OfflineTimeline.locate(
                new long[] {500, 1500, 2500, 3500, 4500, 5500},
                new double[] {0.62, 0.77, 0.78, 0.78, 0.77, 0.62},
                new boolean[] {false, true, false, true, false, true}, 1_000, false);
        if (angleChange.size() != 1 || angleChange.get(0).needsReview) {
            throw new AssertionError("A strongly matched action should stay together through a cut");
        }
        near(angleChange.get(0).firstMatchMs, 1_500, 0);
        near(angleChange.get(0).lastMatchMs, 4_500, 0);
        System.out.println("Offline timeline and outward boundary checks passed.");
    }

    private static void near(long actual, long expected, long tolerance) {
        if (Math.abs(actual - expected) > tolerance) {
            throw new AssertionError("Expected " + expected + " ms, got " + actual + " ms");
        }
    }
}

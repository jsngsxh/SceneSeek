package app.sceneseek;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

final class OfflineTimeline {
    static final double SCENE_CHANGE_SCORE = 0.84;
    private static final double MIN_SCORE = 0.690;
    private static final double MIN_PROMINENCE = 0.04;
    private static final double EDGE_MARGIN = 0.015;
    private static final double CONFIDENCE_MARGIN = 0.020;
    private static final long SHORT_SCENE_SPAN_MS = 2_500;

    static final class Range {
        final long firstMatchMs;
        final long lastMatchMs;
        final double matchScore;
        final double supportScore;
        final boolean needsReview;

        Range(long firstMatchMs, long lastMatchMs, double matchScore, double supportScore, boolean needsReview) {
            this.firstMatchMs = firstMatchMs;
            this.lastMatchMs = lastMatchMs;
            this.matchScore = matchScore;
            this.supportScore = supportScore;
            this.needsReview = needsReview;
        }
    }

    private OfflineTimeline() {}

    static List<Range> locate(long[] times, double[] raw, long intervalMs, boolean separate) {
        return locate(times, raw, new boolean[raw.length], intervalMs, separate);
    }

    // sceneChanges[i] marks a large visual change between sample i and its predecessor.
    static List<Range> locate(long[] times, double[] raw, boolean[] sceneChanges,
            long intervalMs, boolean separate) {
        List<Range> ranges = new ArrayList<>();
        if (raw.length == 0) {
            return ranges;
        }
        double[] filtered = new double[raw.length];
        double neighboringWeight = intervalMs > 1_500 ? 0.08 : 0.18;
        for (int index = 0; index < raw.length; index++) {
            double before = raw[Math.max(0, index - 1)];
            double after = raw[Math.min(raw.length - 1, index + 1)];
            double center = raw[index];
            boolean changedAfter = index + 1 < raw.length && sceneChanges[index + 1];
            double smoothed = center
                    + (sceneChanges[index] ? 0 : neighboringWeight * (before - center))
                    + (changedAfter ? 0 : neighboringWeight * (after - center));
            boolean briefPeak = intervalMs <= 1_500 && raw[index] >= Math.max(before, after) + 0.035;
            filtered[index] = briefPeak ? Math.max(smoothed, raw[index] - 0.006) : smoothed;
        }
        double[] sorted = filtered.clone();
        Arrays.sort(sorted);
        // Positive scenes can fill nearly half a video. Estimate background below the median.
        double background = sorted[2 * (sorted.length - 1) / 5];
        double seed = Math.max(MIN_SCORE, Math.min(0.735, background + MIN_PROMINENCE));
        double edge = seed - EDGE_MARGIN;
        double support = Math.min(edge, Math.max(background + 0.012, edge - 0.018));
        int first = -1;
        int last = -1;
        double best = 0;
        for (int index = 0; index < filtered.length;) {
            if (filtered[index] < edge) {
                index++;
                continue;
            }
            int blockStart = index;
            double blockBest = filtered[index++];
            while (index < filtered.length && filtered[index] >= edge
                    && (!sceneChanges[index]
                            || Math.min(raw[index - 1], raw[index]) >= seed + CONFIDENCE_MARGIN)) {
                blockBest = Math.max(blockBest, filtered[index++]);
            }
            if (blockBest < seed - 0.007) {
                continue;
            }
            if (first >= 0 && !separate
                    && canBridge(times, filtered, sceneChanges, intervalMs, last, blockStart, edge)) {
                last = index - 1;
                best = Math.max(best, blockBest);
            } else {
                if (first >= 0) {
                    addRange(ranges, times, raw, sceneChanges, first, last, best, seed, edge, support);
                }
                first = blockStart;
                last = index - 1;
                best = blockBest;
            }
        }
        if (first != -1) {
            addRange(ranges, times, raw, sceneChanges, first, last, best, seed, edge, support);
        }
        return ranges;
    }

    private static boolean canBridge(long[] times, double[] scores, boolean[] sceneChanges,
            long intervalMs, int left, int right, double edge) {
        if (sceneChanges[right] || times[right] - times[left] > Math.min(5 * intervalMs, 5_000)) {
            return false;
        }
        double total = 0;
        for (int index = left + 1; index < right; index++) {
            if (sceneChanges[index]) {
                return false;
            }
            total += scores[index];
        }
        return total / Math.max(1, right - left - 1) >= edge - 0.015;
    }

    private static void addRange(List<Range> ranges, long[] times, double[] raw, boolean[] sceneChanges,
            int first, int last, double best, double seed, double edge, double support) {
        if (best < seed + 0.004) {
            return;
        }
        boolean bordersSceneChange = first > 0 && last + 1 < raw.length
                && (sceneChanges[first] || sceneChanges[last + 1]);
        double surroundingScore = bordersSceneChange ? Math.max(raw[first - 1], raw[last + 1]) : 0;
        double matchScore = Math.max(edge, best - CONFIDENCE_MARGIN);
        while (first < last && raw[first] < matchScore) {
            first++;
        }
        while (last > first && raw[last] < matchScore) {
            last--;
        }
        // A short shot near a cut needs a clear score rise to count as a confident match.
        boolean needsReview = best < seed + CONFIDENCE_MARGIN
                || (bordersSceneChange && times[last] - times[first] <= SHORT_SCENE_SPAN_MS
                        && best < Math.max(seed, surroundingScore) + MIN_PROMINENCE);
        ranges.add(new Range(times[first], times[last], matchScore, support, needsReview));
    }
}

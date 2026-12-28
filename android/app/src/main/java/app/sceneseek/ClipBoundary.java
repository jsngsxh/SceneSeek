package app.sceneseek;

import java.io.IOException;

final class ClipBoundary {
    private static final long OUTWARD_STEP_MS = 1_250;
    private static final long MAX_EXTENSION_MS = 12_500;
    private static final long DETAIL_MS = 250;
    private static final long MAX_CONTINUITY_GAP_MS = 1_500;
    private static final long MIN_CONTINUOUS_CLIP_MS = 2_000;
    private static final double SAME_VIEW_SCORE = 0.93;

    enum Support { MATCH, UNCERTAIN, MISS }

    record Bounds(long startMs, long endMs) {}

    interface Evidence {
        Support at(long timeMs) throws IOException;
    }

    private ClipBoundary() {}

    static boolean canJoin(Bounds left, Bounds right, Evidence gapEvidence) throws IOException {
        long gap = right.startMs() - left.endMs();
        if (gap < 0 || gap > MAX_CONTINUITY_GAP_MS
                || left.endMs() - left.startMs() < MIN_CONTINUOUS_CLIP_MS
                || right.endMs() - right.startMs() < MIN_CONTINUOUS_CLIP_MS) {
            return false;
        }
        for (int part = 1; part <= 3; part++) {
            if (gapEvidence.at(left.endMs() + gap * part / 4) != Support.MATCH) {
                return false;
            }
        }
        return true;
    }

    static Support classify(double score, double viewSimilarity, double matchScore, double supportScore) {
        // A visually consistent view may extend the clip with weaker semantic evidence.
        if (score >= matchScore || (score >= supportScore && viewSimilarity >= SAME_VIEW_SCORE)) {
            return Support.MATCH;
        }
        return score >= supportScore - 0.008 ? Support.UNCERTAIN : Support.MISS;
    }

    static Bounds refine(long first, long last, long lower, long upper,
            Evidence startEvidence, Evidence endEvidence) throws IOException {
        long start = extend(first, lower, upper, true, startEvidence);
        long end = extend(last, lower, Math.max(last, upper - 1), false, endEvidence);
        if (end == upper - 1) {
            end = upper;
        }
        if (end - start < Math.min(200, upper - lower)) {
            start = Math.max(lower, Math.min(start, upper - 200));
            end = Math.min(upper, start + 200);
        }
        return new Bounds(start, end);
    }

    static long extend(long anchor, long floor, long ceiling, boolean start, Evidence evidence) throws IOException {
        long direction = start ? -1 : 1;
        long limit = start ? Math.max(floor, anchor - MAX_EXTENSION_MS)
                : Math.min(ceiling, anchor + MAX_EXTENSION_MS);
        long lastMatch = anchor;
        long firstMiss = -1;
        long time = anchor;
        while (time != limit) {
            time = start ? Math.max(limit, time - OUTWARD_STEP_MS) : Math.min(limit, time + OUTWARD_STEP_MS);
            Support support = evidence.at(time);
            if (support == Support.MATCH) {
                firstMiss = -1;
                lastMatch = time;
            } else {
                if (firstMiss >= 0) {
                    break;
                }
                firstMiss = time;
                if (support == Support.MISS) {
                    break;
                }
            }
        }
        if (firstMiss < 0) {
            return lastMatch;
        }
        // Narrow the transition between the last supporting frame and the first sustained miss.
        while (Math.abs(firstMiss - lastMatch) > DETAIL_MS) {
            long middle = lastMatch + (firstMiss - lastMatch) / 2;
            if (evidence.at(middle) == Support.MATCH) {
                lastMatch = middle;
            } else {
                firstMiss = middle;
            }
        }
        return lastMatch + direction * (Math.abs(firstMiss - lastMatch) / 2);
    }
}

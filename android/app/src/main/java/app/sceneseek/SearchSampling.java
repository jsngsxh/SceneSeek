package app.sceneseek;

/** Duration-based spacing for the single offline search pass. */
final class SearchSampling {
    private static final long SHORT_VIDEO_MS = 10_000;
    private static final long CURVE_SCALE_MS = 80_000;
    private static final long STEP_MS = 250;
    private static final int MAX_SCAN_FRAMES = 120;

    private SearchSampling() {}

    static long intervalMs(long durationMs) {
        if (durationMs <= SHORT_VIDEO_MS) {
            return 1_000;
        }
        long curveSteps = Math.round(4 * Math.sqrt(1 + (double) (durationMs - SHORT_VIDEO_MS) / CURVE_SCALE_MS));
        long budgetSteps = 1 + (durationMs - 1) / (MAX_SCAN_FRAMES * STEP_MS);
        return Math.max(curveSteps, budgetSteps) * STEP_MS;
    }

    static int frameCount(long durationMs, long intervalMs) {
        return (int) (1 + (durationMs - 1) / intervalMs);
    }

    static long midpointMs(long durationMs, long intervalMs, int index) {
        long startMs = index * intervalMs;
        return startMs + Math.min(intervalMs, durationMs - startMs) / 2;
    }
}

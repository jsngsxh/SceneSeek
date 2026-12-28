package app.sceneseek;

public final class SearchSamplingChecks {
    public static void main(String[] args) {
        expect(5_000, 1_000, 5);
        expect(60_000, 1_250, 48);
        expect(120_000, 1_500, 80);
        expect(1_800_000, 15_000, 120);

        long previousInterval = 0;
        for (long duration = 1; duration <= 7_200_000; duration += 379) {
            long interval = SearchSampling.intervalMs(duration);
            int count = SearchSampling.frameCount(duration, interval);
            long last = SearchSampling.midpointMs(duration, interval, count - 1);
            if (interval < previousInterval || count < 1 || count > 120 || last < 0 || last >= duration) {
                throw new AssertionError("Invalid schedule at " + duration + " ms");
            }
            previousInterval = interval;
        }
        long lastPartial = SearchSampling.midpointMs(5_051, 1_000, 5);
        if (lastPartial != 5_025) throw new AssertionError("Partial final window was not centered");
        System.out.println("Adaptive sampling checks passed.");
    }

    private static void expect(long duration, long interval, int count) {
        long actual = SearchSampling.intervalMs(duration);
        if (actual != interval || SearchSampling.frameCount(duration, actual) != count) {
            throw new AssertionError("Unexpected schedule at " + duration + " ms");
        }
    }
}

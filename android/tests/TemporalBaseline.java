package app.sceneseek;

import java.io.BufferedInputStream;
import java.io.BufferedReader;
import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Runs the production candidate locator against the same samples as the trained model. */
public final class TemporalBaseline {
    public static void main(String[] args) throws Exception {
        if (args.length == 2 && args[0].equals("--sampling-plan")) {
            long duration = Long.parseLong(args[1]);
            long interval = SearchSampling.intervalMs(duration);
            System.out.println(interval);
            for (int index = 0; index < SearchSampling.frameCount(duration, interval); index++) {
                System.out.println(SearchSampling.midpointMs(duration, interval, index));
            }
            return;
        }
        long durationMs = Long.parseLong(args[0]);
        long intervalMs = Long.parseLong(args[1]);
        boolean separate = Boolean.parseBoolean(args[2]);
        DenseFrames dense = args.length == 4 ? DenseFrames.read(Path.of(args[3])) : null;
        List<Long> timeList = new ArrayList<>();
        List<Double> scoreList = new ArrayList<>();
        List<Boolean> changeList = new ArrayList<>();
        try (BufferedReader input = new BufferedReader(new InputStreamReader(System.in))) {
            for (String line; (line = input.readLine()) != null; ) {
                String[] values = line.split("\t");
                timeList.add(Long.parseLong(values[0]));
                scoreList.add(Double.parseDouble(values[1]));
                changeList.add(values.length > 2 && Double.parseDouble(values[2]) < OfflineTimeline.SCENE_CHANGE_SCORE);
            }
        }
        long[] times = timeList.stream().mapToLong(Long::longValue).toArray();
        double[] scores = scoreList.stream().mapToDouble(Double::doubleValue).toArray();
        boolean[] sceneChanges = new boolean[changeList.size()];
        for (int index = 0; index < sceneChanges.length; index++) {
            sceneChanges[index] = changeList.get(index);
        }
        List<OfflineTimeline.Range> ranges = OfflineTimeline.locate(times, scores, sceneChanges, intervalMs, separate);
        List<ClipBoundary.Bounds> output = new ArrayList<>();
        List<Boolean> review = new ArrayList<>();
        for (int index = 0; index < ranges.size(); index++) {
            OfflineTimeline.Range range = ranges.get(index);
            ClipBoundary.Bounds bounds;
            if (dense == null) {
                int first = Arrays.binarySearch(times, range.firstMatchMs);
                int last = Arrays.binarySearch(times, range.lastMatchMs);
                long start = first == 0 ? 0 : (times[first - 1] + times[first]) / 2;
                long end = last == times.length - 1 ? durationMs : (times[last] + times[last + 1]) / 2;
                bounds = new ClipBoundary.Bounds(start, end);
            } else {
                long lower = index == 0 ? 0 : (ranges.get(index - 1).lastMatchMs + range.firstMatchMs) / 2;
                long upper = index + 1 == ranges.size() ? durationMs
                        : (range.lastMatchMs + ranges.get(index + 1).firstMatchMs) / 2;
                bounds = ClipBoundary.refine(range.firstMatchMs, range.lastMatchMs, lower, upper,
                        dense.evidence(range.firstMatchMs, range), dense.evidence(range.lastMatchMs, range));
            }
            int previous = output.size() - 1;
            if (dense != null && !separate && previous >= 0 && review.get(previous) == range.needsReview
                    && ClipBoundary.canJoin(output.get(previous), bounds, dense.continuity(ranges.get(index - 1), range))) {
                output.set(previous, new ClipBoundary.Bounds(output.get(previous).startMs(), bounds.endMs()));
            } else {
                output.add(bounds);
                review.add(range.needsReview);
            }
        }
        for (int index = 0; index < output.size(); index++) {
            ClipBoundary.Bounds bounds = output.get(index);
            System.out.println(bounds.startMs() + "\t" + bounds.endMs() + "\t" + review.get(index));
        }
    }

    private record DenseFrames(long[] times, float[] scores, float[][] vectors) {
        static DenseFrames read(Path path) throws IOException {
            try (DataInputStream input = new DataInputStream(new BufferedInputStream(Files.newInputStream(path)))) {
                int count = input.readInt();
                int width = input.readInt();
                if (count < 1 || width < 1 || Files.size(path) != 8L + 12L * count + 4L * count * width) {
                    throw new IOException("Invalid dense frame cache");
                }
                long[] times = new long[count];
                float[] scores = new float[count];
                float[][] vectors = new float[count][width];
                for (int index = 0; index < count; index++) times[index] = input.readLong();
                for (int index = 0; index < count; index++) scores[index] = input.readFloat();
                for (float[] vector : vectors) {
                    for (int index = 0; index < width; index++) vector[index] = input.readFloat();
                }
                return new DenseFrames(times, scores, vectors);
            }
        }

        private int nearest(long time) {
            int index = Arrays.binarySearch(times, time);
            if (index >= 0) return index;
            index = -index - 1;
            if (index == 0) return 0;
            if (index == times.length || time - times[index - 1] <= times[index] - time) return index - 1;
            return index;
        }

        ClipBoundary.Evidence evidence(long anchor, OfflineTimeline.Range range) {
            float[] reference = vectors[nearest(anchor)];
            return time -> {
                int index = nearest(time);
                return ClipBoundary.classify(scores[index], dot(reference, vectors[index]), range.matchScore, range.supportScore);
            };
        }

        ClipBoundary.Evidence continuity(OfflineTimeline.Range left, OfflineTimeline.Range right) {
            float[] before = vectors[nearest(left.lastMatchMs)];
            float[] after = vectors[nearest(right.firstMatchMs)];
            if (dot(before, after) < OfflineTimeline.SCENE_CHANGE_SCORE) {
                return time -> ClipBoundary.Support.MISS;
            }
            double support = Math.max(left.supportScore, right.supportScore);
            return time -> {
                int index = nearest(time);
                return scores[index] >= support
                        && Math.min(dot(before, vectors[index]), dot(after, vectors[index])) >= OfflineTimeline.SCENE_CHANGE_SCORE
                        ? ClipBoundary.Support.MATCH : ClipBoundary.Support.MISS;
            };
        }

        private static double dot(float[] left, float[] right) {
            double value = 0;
            for (int index = 0; index < left.length; index++) value += left[index] * right[index];
            return value;
        }
    }
}

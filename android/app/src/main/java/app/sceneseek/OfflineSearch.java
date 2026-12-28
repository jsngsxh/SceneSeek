package app.sceneseek;

import android.content.Context;
import android.graphics.Bitmap;
import android.media.MediaMetadataRetriever;
import android.net.Uri;
import android.os.SystemClock;
import android.util.Log;
import com.google.mediapipe.framework.image.BitmapImageBuilder;
import com.google.mediapipe.framework.image.MPImage;
import com.google.mediapipe.tasks.core.BaseOptions;
import com.google.mediapipe.tasks.core.Delegate;
import com.google.mediapipe.tasks.retrieval.universalembedder.UniversalEmbedder;
import com.google.mediapipe.tasks.retrieval.universalembedder.UniversalEmbedderOptions;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

/** All model access and decoding take place on the task worker. */
final class OfflineSearch implements AutoCloseable {
    private static final String MODEL_ASSET = "embeddinggemma-2-text-vision-440m.litertlm";
    private static final long MODEL_BYTES = 387_710_976;
    private static final int CACHE_SIZE = 1_024;
    private static final int FRAME_SIZE = 448;

    static final class Clip {
        final String reason;
        final boolean needsReview;
        long startMs;
        long endMs;

        Clip(long startMs, long endMs, boolean needsReview) {
            this(startMs, endMs, needsReview,
                    needsReview ? "画面相似度较弱，请预览核对。" : "端侧模型定位到相关画面。");
        }

        Clip(long startMs, long endMs, boolean needsReview, String reason) {
            this.startMs = startMs;
            this.endMs = endMs;
            this.needsReview = needsReview;
            this.reason = reason;
        }
    }

    interface Progress {
        void update(String message, int percent);
    }

    private static final class Index {
        final Uri source;
        final long durationMs;
        final LinkedHashMap<Long, float[]> frames = new LinkedHashMap<>(64, 0.75f, true);

        Index(Uri source, long durationMs) {
            this.source = source;
            this.durationMs = durationMs;
        }
    }

    private static final class Timings {
        final long startedAt = SystemClock.elapsedRealtime();
        long decodeMs;
        long visionMs;
        int frames;

        void record(long preparedAt, long scannedAt, long intervalMs, int scanFrames) {
            long scannedMs = scannedAt - preparedAt;
            long refineMs = SystemClock.elapsedRealtime() - scannedAt;
            Log.i("SceneSeekSearch", "interval_ms=" + intervalMs + " scan_frames=" + scanFrames
                    + " prepare_ms=" + (preparedAt - startedAt) + " scan_ms=" + scannedMs
                    + " refine_ms=" + refineMs + " decode_ms=" + decodeMs + " vision_ms=" + visionMs
                    + " vision_frames=" + frames);
        }
    }

    private UniversalEmbedder embedder;
    private Index index;

    List<Clip> find(Context context, Uri source, long durationMs, String query,
            AtomicBoolean cancelled, Progress progress) throws IOException {
        String text = SearchQuery.normalize(query);
        if (durationMs <= 0) {
            throw new IOException("无法读取视频时长。");
        }
        Timings timings = new Timings();
        if (embedder == null) {
            progress.update("正在加载手机里的视觉模型…", -1);
            File model = prepareModel(context);
            checkCancelled(cancelled);
            BaseOptions base = BaseOptions.builder().setModelAssetPath(model.getAbsolutePath()).build();
            UniversalEmbedderOptions options = UniversalEmbedderOptions.builder()
                    .setBaseOptions(base)
                    .setTextDelegate(Delegate.CPU)
                    .setVisionDelegate(Delegate.CPU)
                    .setVisionTokensPerImage(70)
                    .setMaxInputLength(256)
                    .setL2Normalize(true)
                    .setCacheDir(context.getCacheDir().getAbsolutePath())
                    .build();
            embedder = UniversalEmbedder.createFromOptions(context, options);
        }
        checkCancelled(cancelled);
        float[] queryVector = embedder.embedText("task: search result | query: " + text)
                .embeddings().get(0).floatEmbedding();
        if (index == null || !index.source.equals(source) || index.durationMs != durationMs) {
            index = new Index(source, durationMs);
        }
        long interval = SearchSampling.intervalMs(durationMs);
        int expected = SearchSampling.frameCount(durationMs, interval);
        long[] times = new long[expected];
        double[] scores = new double[expected];
        boolean[] sceneChanges = new boolean[expected];
        long preparedAt = SystemClock.elapsedRealtime();
        try (MediaMetadataRetriever retriever = new MediaMetadataRetriever()) {
            retriever.setDataSource(context, source);
            int count = scan(retriever, durationMs, interval, queryVector, cancelled,
                    progress, times, scores, sceneChanges, timings);
            long scannedAt = SystemClock.elapsedRealtime();
            boolean separate = query.contains("每次") || query.contains("分别") || query.contains("单独");
            long[] scanTimes = Arrays.copyOf(times, count);
            boolean[] cuts = Arrays.copyOf(sceneChanges, count);
            List<OfflineTimeline.Range> candidates = OfflineTimeline.locate(scanTimes,
                    Arrays.copyOf(scores, count), cuts, interval, separate);
            List<Clip> clips = refineRanges(retriever, candidates, durationMs, queryVector,
                    cancelled, timings, progress, separate);
            timings.record(preparedAt, scannedAt, interval, count);
            return clips;
        }
    }

    private List<Clip> refineRanges(MediaMetadataRetriever retriever, List<OfflineTimeline.Range> ranges,
            long durationMs, float[] query, AtomicBoolean cancelled, Timings timings, Progress progress,
            boolean separate) throws IOException {
        List<Clip> clips = new ArrayList<>();
        OfflineTimeline.Range previousRange = null;
        for (int position = 0; position < ranges.size(); position++) {
            OfflineTimeline.Range range = ranges.get(position);
            progress.update("正在核对第 " + (position + 1) + "/" + ranges.size() + " 段",
                    82 + 18 * position / ranges.size());
            long lower = position == 0 ? 0 : midpoint(ranges.get(position - 1).lastMatchMs, range.firstMatchMs);
            long upper = position + 1 == ranges.size() ? durationMs
                    : midpoint(range.lastMatchMs, ranges.get(position + 1).firstMatchMs);
            checkCancelled(cancelled);
            ClipBoundary.Bounds bounds = ClipBoundary.refine(range.firstMatchMs, range.lastMatchMs, lower, upper,
                    boundaryEvidence(retriever, range.firstMatchMs, range, query, cancelled, timings),
                    boundaryEvidence(retriever, range.lastMatchMs, range, query, cancelled, timings));
            Clip previous = clips.isEmpty() ? null : clips.get(clips.size() - 1);
            if (!separate && previousRange != null && previous.needsReview == range.needsReview
                    && ClipBoundary.canJoin(new ClipBoundary.Bounds(previous.startMs, previous.endMs), bounds,
                            continuityEvidence(retriever, previousRange, range, query, cancelled, timings))) {
                previous.endMs = bounds.endMs();
            } else {
                clips.add(new Clip(bounds.startMs(), bounds.endMs(), range.needsReview));
            }
            previousRange = range;
        }
        return clips;
    }

    private ClipBoundary.Evidence continuityEvidence(MediaMetadataRetriever retriever, OfflineTimeline.Range left,
            OfflineTimeline.Range right, float[] query, AtomicBoolean cancelled, Timings timings) {
        float[] before = index.frames.get(left.lastMatchMs);
        float[] after = index.frames.get(right.firstMatchMs);
        if (before == null || after == null || dot(before, after) < OfflineTimeline.SCENE_CHANGE_SCORE) {
            return timeMs -> ClipBoundary.Support.MISS;
        }
        double support = Math.max(left.supportScore, right.supportScore);
        return timeMs -> {
            checkCancelled(cancelled);
            float[] vector = frameVector(retriever, timeMs, timings);
            return vector != null && dot(query, vector) >= support
                    && Math.min(dot(before, vector), dot(after, vector)) >= OfflineTimeline.SCENE_CHANGE_SCORE
                    ? ClipBoundary.Support.MATCH : ClipBoundary.Support.MISS;
        };
    }

    private static long midpoint(long left, long right) {
        return left + (right - left) / 2;
    }

    private ClipBoundary.Evidence boundaryEvidence(MediaMetadataRetriever retriever, long anchor,
            OfflineTimeline.Range range, float[] query, AtomicBoolean cancelled, Timings timings) {
        float[] reference = index.frames.get(anchor);
        return timeMs -> {
            checkCancelled(cancelled);
            float[] vector = frameVector(retriever, timeMs, timings);
            if (vector == null) {
                return ClipBoundary.Support.UNCERTAIN;
            }
            double score = dot(query, vector);
            double viewSimilarity = reference != null && score < range.matchScore && score >= range.supportScore
                    ? dot(reference, vector) : -1;
            return ClipBoundary.classify(score, viewSimilarity, range.matchScore, range.supportScore);
        };
    }

    private static File prepareModel(Context context) throws IOException {
        File directory = context.getNoBackupFilesDir();
        File model = new File(directory, MODEL_ASSET);
        if (model.isFile() && model.length() == MODEL_BYTES) {
            return model;
        }
        File staging = File.createTempFile("visual-model-", ".tmp", directory);
        try (InputStream contents = context.getAssets().open(MODEL_ASSET)) {
            Files.copy(contents, staging.toPath(), StandardCopyOption.REPLACE_EXISTING);
            if (staging.length() != MODEL_BYTES) {
                throw new IOException("安装包内的离线模型文件不完整。");
            }
            Files.move(staging.toPath(), model.toPath(), StandardCopyOption.REPLACE_EXISTING);
            return model;
        } finally {
            Files.deleteIfExists(staging.toPath());
        }
    }

    private int scan(MediaMetadataRetriever retriever, long durationMs, long interval, float[] query,
            AtomicBoolean cancelled, Progress progress, long[] times, double[] scores,
            boolean[] sceneChanges, Timings timings) throws IOException {
        int count = 0;
        float[] previous = null;
        for (int sample = 0; sample < times.length; sample++) {
            checkCancelled(cancelled);
            long timeMs = SearchSampling.midpointMs(durationMs, interval, sample);
            progress.update("正在搜索画面 " + (sample + 1) + "/" + times.length,
                    82 * sample / times.length);
            float[] vector = frameVector(retriever, timeMs, timings);
            if (vector != null) {
                times[count] = timeMs;
                sceneChanges[count] = previous != null && dot(previous, vector) < OfflineTimeline.SCENE_CHANGE_SCORE;
                scores[count++] = dot(query, vector);
                previous = vector;
            }
        }
        if (count == 0) {
            throw new IOException("手机无法解码这条视频的画面。");
        }
        return count;
    }

    private float[] frameVector(MediaMetadataRetriever retriever, long timeMs, Timings timings) {
        float[] cached = index.frames.get(timeMs);
        if (cached != null) {
            return cached;
        }
        long started = SystemClock.elapsedRealtime();
        Bitmap bitmap = retriever.getScaledFrameAtTime(
                timeMs * 1_000, MediaMetadataRetriever.OPTION_CLOSEST, FRAME_SIZE, FRAME_SIZE);
        timings.decodeMs += SystemClock.elapsedRealtime() - started;
        if (bitmap == null) {
            return null;
        }
        if (bitmap.getConfig() != Bitmap.Config.ARGB_8888) {
            Bitmap converted = bitmap.copy(Bitmap.Config.ARGB_8888, false);
            bitmap.recycle();
            bitmap = converted;
            if (bitmap == null) {
                return null;
            }
        }
        try (MPImage image = new BitmapImageBuilder(bitmap).build()) {
            long modelStarted = SystemClock.elapsedRealtime();
            float[] vector = embedder.embedImage(image).embeddings().get(0).floatEmbedding();
            timings.visionMs += SystemClock.elapsedRealtime() - modelStarted;
            timings.frames++;
            if (index.frames.size() == CACHE_SIZE) {
                index.frames.remove(index.frames.keySet().iterator().next());
            }
            index.frames.put(timeMs, vector);
            return vector;
        } finally {
            if (!bitmap.isRecycled()) {
                bitmap.recycle();
            }
        }
    }

    private static double dot(float[] left, float[] right) {
        double product = 0;
        for (int index = 0; index < left.length; index++) {
            product += left[index] * right[index];
        }
        return product;
    }

    private static void checkCancelled(AtomicBoolean cancelled) throws IOException {
        if (cancelled.get()) {
            throw new IOException("已取消搜索。");
        }
    }

    void forgetVideo() {
        index = null;
    }

    @Override
    public void close() {
        forgetVideo();
        if (embedder != null) {
            embedder.close();
            embedder = null;
        }
    }
}

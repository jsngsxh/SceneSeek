package app.sceneseek;

import android.content.Context;
import android.graphics.Bitmap;
import android.media.MediaMetadataRetriever;
import android.net.Uri;
import android.os.SystemClock;
import android.util.Log;
import com.google.mediapipe.framework.image.BitmapImageBuilder;
import com.google.mediapipe.framework.image.MPImage;
import com.google.mediapipe.tasks.components.containers.Landmark;
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark;
import com.google.mediapipe.tasks.core.BaseOptions;
import com.google.mediapipe.tasks.vision.objectdetector.ObjectDetector;
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker;
import java.io.IOException;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.stream.Collectors;

final class PushUpSearch {
    private static final int SCAN_FRAME_SIZE = 1280;
    private static final int DETAIL_MS = 250;
    private static final int[][] ARMS = {{11, 13, 15}, {12, 14, 16}};
    private static final int[][] LEGS = {{23, 25, 27}, {24, 26, 28}};

    private PushUpSearch() {}

    private record Box(int l, int t, int r, int b) {
        int width() { return r - l; }
        int height() { return b - t; }
        double x() { return (l + r) / 2.0; }
        double y() { return (t + b) / 2.0; }

        double iou(Box other) {
            long area = (long) Math.max(0, Math.min(r, other.r) - Math.max(l, other.l))
                    * Math.max(0, Math.min(b, other.b) - Math.max(t, other.t));
            return (double) area / ((long) width() * height() + (long) other.width() * other.height() - area);
        }

        Bitmap crop(Bitmap image, double padding) {
            int dx = (int) Math.round(width() * (0.5 + padding));
            int dy = (int) Math.round(height() * (0.5 + padding));
            int cx = (int) Math.round(x()), cy = (int) Math.round(y());
            int left = Math.max(0, cx - dx), right = Math.min(image.getWidth(), cx + dx);
            int top = Math.max(0, cy - dy), bottom = Math.min(image.getHeight(), cy + dy);
            return Bitmap.createBitmap(image, left, top, right - left, bottom - top);
        }
    }

    private record Detection(Box box, float score) {}
    private record Seen(long time, Box box, double darkness, float score, boolean clipped) {}
    private record Link(double score, int track, int person) {}
    private record Window(long start, long end, List<Seen> track, long lastSupport, boolean visible) {}
    private record Frame(long time, Bitmap image) {}
    private record Sample(long time, double torso, double body, double arms, double knees, double handDrop,
                          boolean braced) {
        boolean onFloor() {
            return Double.isFinite(arms) && torso <= 0.72 && body <= 0.68;
        }
    }

    static List<OfflineSearch.Clip> find(Context context, Uri source, long duration, String query,
            AtomicBoolean cancelled, OfflineSearch.Progress progress) throws IOException {
        long began = SystemClock.elapsedRealtime();
        boolean dark = query.contains("黑");
        LocalActionReview vision = new LocalActionReview(context);
        List<OfflineSearch.Clip> clips = new ArrayList<>();
        try (MediaMetadataRetriever decoder = new MediaMetadataRetriever()) {
            decoder.setDataSource(context, source);
            progress.update("正在加载离线人物模型…", -1);
            List<List<Seen>> tracks = scan(context, decoder, duration, dark, cancelled, progress);
            List<Window> windows = windows(tracks, duration);
            long scanned = SystemClock.elapsedRealtime();
            if (!windows.isEmpty()) {
                progress.update("正在核对俯卧撑动作…", 82);
                var options = PoseLandmarker.PoseLandmarkerOptions.builder()
                        .setBaseOptions(BaseOptions.builder().setModelAssetPath("pose-landmarker-lite.task").build())
                        .setMinPoseDetectionConfidence(.28f).setMinPosePresenceConfidence(.32f).build();
                try (PoseLandmarker pose = PoseLandmarker.createFromOptions(context, options)) {
                    for (int i = 0; i < windows.size(); i++) {
                        checkCancelled(cancelled);
                        int percent = 82 + 17 * i / windows.size();
                        progress.update("正在核对动作 " + (i + 1) + "/" + windows.size(), percent);
                        OfflineSearch.Clip hit = review(decoder, windows.get(i), duration, query, vision, pose,
                                cancelled, () -> progress.update("正在用手机模型复核远景动作…", percent));
                        if (hit != null) {
                            clips.add(hit);
                        }
                    }
                }
            }
            Log.i("SceneSeekAction", "scan_ms=" + (scanned - began)
                    + " total_ms=" + (SystemClock.elapsedRealtime() - began)
                    + " candidates=" + windows.size() + " local_vision=" + vision.available());
        }
        return unique(clips);
    }

    private static List<List<Seen>> scan(Context context, MediaMetadataRetriever decoder, long duration,
            boolean dark, AtomicBoolean cancelled, OfflineSearch.Progress progress) throws IOException {
        var options = ObjectDetector.ObjectDetectorOptions.builder()
                .setBaseOptions(BaseOptions.builder().setModelAssetPath("efficientdet-lite0.tflite").build())
                .setCategoryAllowlist(Collections.singletonList("person")).setScoreThreshold(.18f)
                .setMaxResults(20).build();
        List<List<Seen>> tracks = new ArrayList<>();
        int interval = (int) Math.max(1_000, 1 + (duration - 1) / 240);
        int count = (int) (1 + (duration - 1) / interval);
        int decoded = 0;
        try (ObjectDetector first = ObjectDetector.createFromOptions(context, options);
             ObjectDetector second = ObjectDetector.createFromOptions(context, options)) {
            var workers = Executors.newFixedThreadPool(2);
            var detectors = new ArrayBlockingQueue<ObjectDetector>(2);
            detectors.add(first);
            detectors.add(second);
            var pending = new ArrayDeque<Future<List<Seen>>>();
            try {
                for (int i = 0; i < count; i++) {
                    checkCancelled(cancelled);
                    long time = Math.min(duration - 1, (long) i * interval + Math.min(250, interval / 2));
                    progress.update("全片找人 " + (i + 1) + "/" + count, 78 * i / count);
                    Bitmap image = frame(decoder, time);
                    if (image == null) {
                        continue;
                    }
                    decoded++;
                    boolean tile = i % 2 == 0;
                    pending.addLast(workers.submit(() -> {
                        ObjectDetector detector = null;
                        try {
                            checkCancelled(cancelled);
                            detector = detectors.take();
                            return people(detector, image, time, tile, dark, cancelled);
                        } finally {
                            if (detector != null) {
                                detectors.add(detector);
                            }
                            image.recycle();
                        }
                    }));
                    if (pending.size() >= 4) {
                        attach(tracks, pending.removeFirst().get(), interval);
                    }
                }
                while (!pending.isEmpty()) {
                    checkCancelled(cancelled);
                    attach(tracks, pending.removeFirst().get(), interval);
                }
            } catch (InterruptedException interruption) {
                Thread.currentThread().interrupt();
                throw new IOException("搜索已取消。", interruption);
            } catch (ExecutionException failure) {
                if (failure.getCause() instanceof OutOfMemoryError oom) {
                    throw oom;
                }
                throw new IOException("人物检测未完成。", failure.getCause());
            } finally {
                workers.shutdown();
                boolean interrupted = Thread.interrupted();
                while (!workers.isTerminated()) {
                    try {
                        workers.awaitTermination(250, TimeUnit.MILLISECONDS);
                    } catch (InterruptedException ignored) {
                        interrupted = true;
                    }
                }
                if (interrupted) {
                    Thread.currentThread().interrupt();
                }
            }
        }
        if (decoded == 0) {
            throw new IOException("手机无法解码这条视频。");
        }
        return tracks;
    }

    private static List<Seen> people(ObjectDetector detector, Bitmap image, long time, boolean tiled,
            boolean dark, AtomicBoolean cancelled) throws IOException {
        int width = image.getWidth(), height = image.getHeight();
        List<Detection> detections = new ArrayList<>();
        detect(detector, image, 0, 0, width, height, detections);
        if (tiled) {
            boolean horizontal = width >= height;
            int length = horizontal ? width : height;
            for (int at : new int[]{0, length / 4, length - length / 2}) {
                checkCancelled(cancelled);
                int x = horizontal ? at : 0, y = horizontal ? 0 : at;
                int w = horizontal ? width / 2 : width, h = horizontal ? height : height / 2;
                Bitmap tile = Bitmap.createBitmap(image, x, y, w, h);
                try {
                    detect(detector, tile, x, y, width, height, detections);
                } finally {
                    if (tile != image) tile.recycle();
                }
            }
        }
        detections.sort(Comparator.comparingDouble((Detection d) -> d.score()).reversed());
        List<Box> kept = new ArrayList<>();
        List<Seen> people = new ArrayList<>();
        int edge = Math.max(2, Math.min(width, height) / 100);
        for (Detection detection : detections) {
            Box box = detection.box();
            if (kept.stream().anyMatch(previous -> box.iou(previous) >= .45)) {
                continue;
            }
            kept.add(box);
            double darkness = darkness(image, box);
            if (!dark || darkness >= .16) {
                boolean clipped = Math.min(Math.min(box.l, width - box.r),
                        Math.min(box.t, height - box.b)) <= edge;
                people.add(new Seen(time, box, darkness, detection.score(), clipped));
            }
        }
        people.sort(Comparator.comparingDouble((Seen s) -> Math.sqrt((dark ? s.darkness() : 1) * s.score())
                * Math.sqrt(Math.sqrt((double) s.box().width() * s.box().height()))).reversed());
        return people.subList(0, Math.min(6, people.size()));
    }

    private static void detect(ObjectDetector detector, Bitmap bitmap, int x, int y, int width, int height,
            List<Detection> output) {
        try (MPImage image = new BitmapImageBuilder(bitmap).build()) {
            for (var detection : detector.detect(image).detections()) {
                var bounds = detection.boundingBox();
                Box box = new Box(Math.max(0, Math.round(x + bounds.left)),
                        Math.max(0, Math.round(y + bounds.top)), Math.min(width, Math.round(x + bounds.right)),
                        Math.min(height, Math.round(y + bounds.bottom)));
                if (box.width() >= 12 && box.height() >= height * .055 && !detection.categories().isEmpty()) {
                    output.add(new Detection(box, detection.categories().get(0).score()));
                }
            }
        }
    }

    private static double darkness(Bitmap image, Box box) {
        int left = box.l + box.width() / 5, right = box.l + 4 * box.width() / 5;
        int top = box.t + box.height() / 5, bottom = box.t + 4 * box.height() / 5;
        int[] pixels = new int[(right - left) * (bottom - top)];
        image.getPixels(pixels, 0, right - left, left, top, right - left, bottom - top);
        int dark = 0;
        for (int rgb : pixels) {
            if ((rgb & 255) <= 85 && ((rgb >>> 8) & 255) <= 85 && ((rgb >>> 16) & 255) <= 85) {
                dark++;
            }
        }
        return (double) dark / pixels.length;
    }

    private static void attach(List<List<Seen>> tracks, List<Seen> people, int interval) {
        if (people.isEmpty()) return;
        long time = people.get(0).time();
        List<Link> links = new ArrayList<>();
        for (int i = 0; i < tracks.size(); i++) {
            List<Seen> track = tracks.get(i);
            Seen previous = track.get(track.size() - 1);
            if (time - previous.time() > Math.max(2500, 2L * interval)) continue;
            Box a = previous.box();
            for (int j = 0; j < people.size(); j++) {
                Box b = people.get(j).box();
                double iou = a.iou(b), distance = Math.hypot(a.x() - b.x(), a.y() - b.y());
                if (iou >= .12 || distance <= .32 * Math.max(a.height(), b.height())) {
                    links.add(new Link(iou - distance / a.height() * .08, i, j));
                }
            }
        }
        links.sort(Comparator.comparingDouble(Link::score).reversed()
                .thenComparing(Comparator.comparingInt(Link::track).reversed())
                .thenComparing(Comparator.comparingInt(Link::person).reversed()));
        boolean[] trackUsed = new boolean[tracks.size()], personUsed = new boolean[people.size()];
        for (Link link : links) {
            if (!trackUsed[link.track()] && !personUsed[link.person()]) {
                tracks.get(link.track()).add(people.get(link.person()));
                trackUsed[link.track()] = personUsed[link.person()] = true;
            }
        }
        for (int i = 0; i < people.size(); i++) {
            if (!personUsed[i]) tracks.add(new ArrayList<>(Collections.singletonList(people.get(i))));
        }
    }

    private static List<Window> windows(List<List<Seen>> tracks, long duration) {
        List<Window> out = new ArrayList<>();
        for (List<Seen> track : tracks) {
            List<Seen> group = new ArrayList<>();
            for (int i = 0; i < track.size(); i++) {
                Seen point = track.get(i);
                Box box = point.box();
                if (box.width() < 1.12 * box.height() && !lowered(track, i)) continue;
                if (!group.isEmpty() && (point.time() - group.get(group.size() - 1).time() > 2_000
                        || point.time() - group.get(0).time() >= 6_000)) {
                    addWindow(out, group, track, duration);
                    group.clear();
                }
                group.add(point);
            }
            addWindow(out, group, track, duration);
        }
        out.sort(Comparator.comparingLong(Window::start));
        return out;
    }

    private static boolean lowered(List<Seen> track, int index) {
        Seen point = track.get(index);
        Box box = point.box();
        if (box.width() < box.height() * .62) return false;
        for (int i = index - 1; i >= 0 && point.time() - track.get(i).time() <= 3_000; i--) {
            Box before = track.get(i).box();
            if (box.height() <= before.height() * .78 && Math.abs(box.b - before.b) < before.height() * .24
                    && Math.abs(box.x() - before.x()) < before.height() * .35) return true;
        }
        return false;
    }

    private static void addWindow(List<Window> result, List<Seen> group, List<Seen> track, long duration) {
        if (group.isEmpty()) return;
        boolean isolated = group.size() == 1;
        Box b = group.get(0).box();
        if (isolated && (track.size() < 3 || b.width() < b.height() * 1.25)) return;
        long start = Math.max(0, group.get(0).time() - (isolated ? 2_000 : 500) - 1_000);
        long last = group.get(group.size() - 1).time();
        result.add(new Window(start, Math.min(duration, last + 1_250), track, last,
                group.stream().anyMatch(value -> !value.clipped())));
    }

    private static OfflineSearch.Clip review(MediaMetadataRetriever decoder, Window window, long duration,
            String query, LocalActionReview vision, PoseLandmarker pose, AtomicBoolean cancelled, Runnable status)
            throws IOException {
        List<Frame> frames = new ArrayList<>();
        try {
            for (long time = window.start(); time < window.end(); time += DETAIL_MS) {
                checkCancelled(cancelled);
                Bitmap image = frame(decoder, time);
                if (image != null) frames.add(new Frame(time, image));
            }
            if (frames.size() < 3) return null;
            List<Sample> samples = poses(pose, frames, window.track(), .40, cancelled);
            long[] cycle = cycle(samples);
            boolean motion = hasFloorMotion(samples);
            Frame mid = frames.get(frames.size() / 2);
            if (cycle == null && motion && boxAt(window.track(), mid.time()).width() >= mid.image().getWidth() / 7) {
                cycle = cycle(poses(pose, frames, window.track(), .22, cancelled));
            }
            if (cycle != null) {
                return new OfflineSearch.Clip(cycle[0], cycle[1], false, "看到同一人物屈肘下降并撑起。");
            }
            if (motion && window.visible() && vision.available()) {
                status.run();
                Box stable = stableBox(window, frames.get(0).time(), frames.get(frames.size() - 1).time());
                try {
                    LocalActionReview.Result result = inspect(vision, frames, window.track(), stable, query, false,
                            cancelled);
                    if (result.status().equals("reject")) return null;
                    if (result.status().equals("match")) {
                        long end = result.endMs();
                        if (window.lastSupport() >= end + 500 || frames.get(frames.size() - 1).time() >= end + 750) {
                            final long last = end;
                            List<Frame> tail = frames.stream().filter(f -> f.time() >= last - 1_000
                                    && f.time() <= last + 1_750).collect(Collectors.toList());
                            try {
                                LocalActionReview.Result more = inspect(vision, tail, window.track(), stable, query,
                                        true, cancelled);
                                if (more.status().equals("match") && more.startMs() <= end) {
                                    end = Math.max(end, more.endMs());
                                }
                            } catch (IOException failure) {
                                checkCancelled(cancelled);
                                Log.w("SceneSeekAction", "Tail review could not complete", failure);
                            }
                        }
                        long cap = end + 500;
                        for (Sample sample : samples) {
                            if (sample.time() > end && sample.time() <= Math.min(cap, end + 250)
                                    && sample.onFloor() && sample.arms() >= 135 && sample.handDrop() >= .12) {
                                end = sample.time();
                            }
                        }
                        return new OfflineSearch.Clip(result.startMs(), Math.min(duration, end), false,
                                "已用连续画面复核目标的俯卧撑动作。");
                    }
                } catch (IOException failure) {
                    checkCancelled(cancelled);
                    Log.w("SceneSeekAction", "Local action review unavailable", failure);
                }
            }
            String reason = window.visible() ? "人物动作证据不足，请预览核对。" : "目标局部出画，请预览核对。";
            return new OfflineSearch.Clip(window.start(), window.end(), true, reason);
        } finally {
            for (Frame frame : frames) frame.image().recycle();
        }
    }

    private static LocalActionReview.Result inspect(LocalActionReview vision, List<Frame> frames, List<Seen> track,
            Box stable, String query, boolean tail, AtomicBoolean cancelled) throws IOException {
        if (frames.size() < 3) return new LocalActionReview.Result("review", 0, 0);
        List<LocalActionReview.Picture> pictures = new ArrayList<>();
        int count = Math.min(frames.size(), tail ? 8 : 7);
        try {
            for (int i = 0; i < count; i++) {
                checkCancelled(cancelled);
                Frame frame = frames.get((int) Math.round(i * (frames.size() - 1.0) / (count - 1)));
                Box box = stable == null ? boxAt(track, frame.time()) : stable;
                Bitmap image = box.crop(frame.image(), stable == null ? .48 : 0);
                if (image == frame.image()) image = image.copy(Bitmap.Config.ARGB_8888, false);
                if (Math.max(image.getWidth(), image.getHeight()) > 448) {
                    double scale = 448.0 / Math.max(image.getWidth(), image.getHeight());
                    Bitmap small = Bitmap.createScaledBitmap(image, Math.max(1, (int) Math.round(image.getWidth() * scale)),
                            Math.max(1, (int) Math.round(image.getHeight() * scale)), true);
                    if (small != image) image.recycle();
                    image = small;
                }
                pictures.add(new LocalActionReview.Picture(frame.time(), image));
            }
            return vision.run(pictures, query, tail, cancelled);
        } finally {
            for (var picture : pictures) picture.crop().recycle();
        }
    }

    private static List<Sample> poses(PoseLandmarker pose, List<Frame> frames, List<Seen> track, double padding,
            AtomicBoolean cancelled) throws IOException {
        List<Sample> samples = new ArrayList<>();
        for (Frame frame : frames) {
            checkCancelled(cancelled);
            Bitmap crop = boxAt(track, frame.time()).crop(frame.image(), padding);
            try (MPImage input = new BitmapImageBuilder(crop).build()) {
                var result = pose.detect(input);
                if (result.landmarks().isEmpty() || result.worldLandmarks().isEmpty()) continue;
                var image = result.landmarks().get(0);
                var world = result.worldLandmarks().get(0);
                boolean braced = image.get(15).y() > image.get(11).y() && image.get(16).y() > image.get(12).y();
                samples.add(new Sample(frame.time(), slope(world, 23), slope(world, 27),
                        angle(world, image, ARMS, .4f), angle(world, image, LEGS, .18f),
                        (world.get(15).y() + world.get(16).y() - world.get(11).y() - world.get(12).y()) / 2,
                        braced));
            } finally {
                if (crop != frame.image()) crop.recycle();
            }
        }
        return samples;
    }

    private static double slope(List<Landmark> joints, int lower) {
        Landmark s1 = joints.get(11), s2 = joints.get(12), a = joints.get(lower), b = joints.get(lower + 1);
        double x = s1.x() + s2.x() - a.x() - b.x(), y = s1.y() + s2.y() - a.y() - b.y();
        double z = s1.z() + s2.z() - a.z() - b.z();
        double length = Math.sqrt(x*x + y*y + z*z);
        return length < .02 ? 1 : Math.abs(y) / length;
    }

    private static double angle(List<Landmark> joints, List<NormalizedLandmark> image, int[][] sides, float visibility) {
        double sum = 0;
        int count = 0;
        for (int[] side : sides) {
            int i = side[0], j = side[1], k = side[2];
            if (image.get(i).visibility().orElse(0f) < visibility || image.get(j).visibility().orElse(0f) < visibility
                    || image.get(k).visibility().orElse(0f) < visibility) continue;
            Landmark a = joints.get(i), b = joints.get(j), c = joints.get(k);
            double x = a.x()-b.x(), y = a.y()-b.y(), z = a.z()-b.z();
            double X = c.x()-b.x(), Y = c.y()-b.y(), Z = c.z()-b.z();
            double norm = Math.sqrt((x*x+y*y+z*z)*(X*X+Y*Y+Z*Z));
            if (norm <= .0001) continue;
            sum += Math.toDegrees(Math.acos(Math.max(-1, Math.min(1, (x*X+y*Y+z*Z)/norm))));
            count++;
        }
        return count == 0 ? Double.NaN : sum / count;
    }

    private static long[] cycle(List<Sample> poses) {
        List<Sample> eligible = poses.stream().filter(p -> p.braced() && p.torso() <= .72 && p.body() <= .70
                && Double.isFinite(p.arms())).collect(Collectors.toList());
        for (Sample low : eligible) {
            if (low.arms() > 130) continue;
            Sample before = null;
            for (Sample high : eligible) {
                if (high.arms() < Math.max(145, low.arms() + 25) || !(high.knees() >= 140)) continue;
                long delta = high.time() - low.time();
                if (delta < 0 && delta >= -1_500) before = high;
                if (before != null && delta > 0 && delta <= 1_500) {
                    return new long[]{before.time(), high.time()};
                }
            }
        }
        return null;
    }

    private static boolean hasFloorMotion(List<Sample> poses) {
        for (Sample high : poses) {
            if (!high.onFloor() || high.handDrop() < .12 || high.arms() < 135) continue;
            for (Sample low : poses) {
                long gap = Math.abs(high.time() - low.time());
                if (low.onFloor() && gap >= 250 && gap <= 2_000 && low.arms() <= high.arms() - 12) return true;
            }
        }
        return false;
    }

    private static Box boxAt(List<Seen> track, long time) {
        Seen previous = track.get(0);
        for (Seen current : track) {
            if (current.time() >= time) {
                if (current == previous) return current.box();
                double f = (double) (time - previous.time()) / (current.time() - previous.time());
                Box a = previous.box(), b = current.box();
                return new Box(interpolate(a.l, b.l, f), interpolate(a.t, b.t, f),
                        interpolate(a.r, b.r, f), interpolate(a.b, b.b, f));
            }
            previous = current;
        }
        return previous.box();
    }

    private static int interpolate(int a, int b, double f) {
        return (int) Math.round(a + (b - a) * f);
    }

    private static Box stableBox(Window window, long start, long end) {
        List<Box> boxes = window.track().stream().filter(o -> o.time() >= start && o.time() <= end)
                .map(Seen::box).collect(Collectors.toList());
        if (boxes.size() < 3) return null;
        double[] w = boxes.stream().mapToDouble(Box::width).sorted().toArray();
        double[] h = boxes.stream().mapToDouble(Box::height).sorted().toArray();
        double[] x = boxes.stream().mapToDouble(Box::x).sorted().toArray();
        double[] y = boxes.stream().mapToDouble(value -> value.b).sorted().toArray();
        double width = quantile(w, .5), height = quantile(h, .5);
        if (quantile(x, .9) - quantile(x, .1) > width * .6 || quantile(y, .9) - quantile(y, .1) > height * .65
                || quantile(h, .9) > height * 1.6) return null;
        double cx = quantile(x, .5), ground = quantile(y, .5), span = Math.max(width * 1.3, height);
        return new Box((int) Math.round(cx - span), (int) Math.round(ground - 1.85 * height),
                (int) Math.round(cx + span), (int) Math.round(ground + .55 * height));
    }

    private static double quantile(double[] sorted, double p) {
        double index = p * (sorted.length - 1);
        int left = (int) index, right = Math.min(left + 1, sorted.length - 1);
        return sorted[left] + (sorted[right] - sorted[left]) * (index - left);
    }

    private static List<OfflineSearch.Clip> unique(List<OfflineSearch.Clip> input) {
        input.sort(Comparator.comparing((OfflineSearch.Clip clip) -> clip.needsReview)
                .thenComparingLong(clip -> clip.startMs - clip.endMs));
        List<OfflineSearch.Clip> keep = new ArrayList<>();
        for (OfflineSearch.Clip clip : input) {
            boolean duplicate = keep.stream().anyMatch(previous -> {
                long overlap = Math.max(0, Math.min(clip.endMs, previous.endMs) - Math.max(clip.startMs, previous.startMs));
                long span = Math.max(clip.endMs, previous.endMs) - Math.min(clip.startMs, previous.startMs);
                return clip.startMs == previous.startMs || 2 * overlap >= span;
            });
            if (!duplicate) keep.add(clip);
        }
        keep.sort(Comparator.comparingLong(clip -> clip.startMs));
        return keep;
    }

    private static Bitmap frame(MediaMetadataRetriever decoder, long time) {
        Bitmap image = decoder.getScaledFrameAtTime(time * 1_000,
                MediaMetadataRetriever.OPTION_CLOSEST, SCAN_FRAME_SIZE, SCAN_FRAME_SIZE);
        if (image != null && image.getConfig() != Bitmap.Config.ARGB_8888) {
            Bitmap rgba = image.copy(Bitmap.Config.ARGB_8888, false);
            image.recycle();
            return rgba;
        }
        return image;
    }

    static void checkCancelled(AtomicBoolean cancelled) throws IOException {
        if (cancelled.get() || Thread.currentThread().isInterrupted()) {
            throw new IOException("已取消搜索。");
        }
    }
}

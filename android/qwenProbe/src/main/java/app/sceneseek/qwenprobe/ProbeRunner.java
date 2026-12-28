package app.sceneseek.qwenprobe;

import android.content.Context;
import android.graphics.Bitmap;
import android.media.MediaMetadataRetriever;
import android.net.Uri;
import android.os.SystemClock;
import org.json.JSONException;
import org.json.JSONObject;
import org.json.JSONTokener;
import java.io.BufferedReader;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

final class ProbeRunner {
    private static final String EXECUTABLE = "libsceneseek_qwen_probe.so";
    private static final int MAX_RUN_MS = 10 * 60_000;
    private static final long BUDGET_KIB = 5_000_000_000L / 1024;
    private static final String PID_PREFIX = "SCENESEEK_NATIVE_PID=";
    private static final String TEMPLATE = """
            {%- for message in messages -%}
            {{ '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}
            {%- endfor -%}
            {%- if add_generation_prompt -%}{{ '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}{%- endif -%}
            """;
    private static final String SCHEMA = """
            {"type":"object","properties":{"evidence":{"type":"string"},
            "status":{"type":"string","enum":["match","no_match","uncertain"]}},
            "required":["evidence","status"],"additionalProperties":false}
            """;

    interface Progress {
        void show(String message);
    }

    private ProbeRunner() {}

    static boolean runtimeAvailable(Context context) {
        return new File(context.getApplicationInfo().nativeLibraryDir, EXECUTABLE).isFile();
    }

    static String run(Context context, File model, File projector, Uri source, long startMs, long endMs,
            int frameCount, String query, AtomicBoolean cancelled, Progress progress)
            throws IOException, InterruptedException, JSONException {
        long startedAt = SystemClock.elapsedRealtime();
        File library = new File(context.getApplicationInfo().nativeLibraryDir);
        File executable = new File(library, EXECUTABLE);
        if (!executable.isFile()) {
            throw new IOException("该设备没有加载 ARM64 推理运行库。");
        }
        File work = Files.createTempDirectory(context.getCacheDir().toPath(), "qwen-probe-").toFile();
        try {
            List<String> images = new ArrayList<>();
            List<Long> timestamps = new ArrayList<>();
            try (MediaMetadataRetriever retriever = new MediaMetadataRetriever()) {
                retriever.setDataSource(context, source);
                for (int index = 0; index < frameCount; index++) {
                    checkCancelled(cancelled);
                    progress.show("提取画面 " + (index + 1) + "/" + frameCount);
                    long time = startMs + (endMs - startMs) * (2 * index + 1) / (2 * frameCount);
                    File output = new File(work, "frame-" + index + ".jpg");
                    writeFrame(retriever, time, output);
                    images.add(output.getAbsolutePath());
                    timestamps.add(time);
                }
            }

            int threads = Math.max(1, Math.min(4, Runtime.getRuntime().availableProcessors()));
            String threadCount = Integer.toString(threads);
            String prompt = prompt(timestamps, query);
            File diagnostics = new File(work, "runtime.log");
            List<String> args = Arrays.asList(
                    "/system/bin/sh", "-c", "printf 'SCENESEEK_NATIVE_PID=%s\\n' \"$$\"; exec \"$@\"", "qwen-probe",
                    executable.getAbsolutePath(), "-m", model.getAbsolutePath(), "--mmproj", projector.getAbsolutePath(),
                    "--image", String.join(",", images), "-p", prompt, "--jinja", "--chat-template", TEMPLATE,
                    "--json-schema", SCHEMA, "-ngl", "0", "--no-mmproj-offload", "--device", "none",
                    "-t", threadCount, "-tb", threadCount, "-c", "4096", "-b", "256", "-ub", "128",
                    "-n", "192", "--temp", "0", "--image-max-tokens", "256", "--no-warmup", "--log-verbosity", "2");
            ProcessBuilder builder = new ProcessBuilder(args).directory(library).redirectError(diagnostics);
            builder.environment().put("LD_LIBRARY_PATH", library.getAbsolutePath());
            builder.environment().put("LC_ALL", "C.UTF-8");
            checkCancelled(cancelled);
            long inferenceStarted = SystemClock.elapsedRealtime();
            progress.show("在手机 CPU 上加载模型并分析画面…");
            java.lang.Process process = builder.start();
            MemoryMonitor monitor = null;
            StringBuilder output = new StringBuilder();
            try (BufferedReader reader = new BufferedReader(new InputStreamReader(
                    process.getInputStream(), StandardCharsets.UTF_8))) {
                process.getOutputStream().close();
                monitor = new MemoryMonitor(process, cancelled, inferenceStarted);
                monitor.start();
                String first = reader.readLine();
                if (first != null && first.startsWith(PID_PREFIX)) {
                    monitor.pid = Integer.parseInt(first.substring(PID_PREFIX.length()));
                } else if (first != null) {
                    output.append(first).append('\n');
                }
                for (String line; (line = reader.readLine()) != null;) {
                    if (output.length() < 24_000) {
                        output.append(line).append('\n');
                    }
                }
                if (!process.waitFor(5, TimeUnit.SECONDS)) {
                    throw new IOException("推理进程没有正常退出。");
                }
                checkCancelled(cancelled);
                if (monitor.timedOut) {
                    throw new IOException("本次试跑超过 10 分钟。");
                }
                if (process.exitValue() != 0) {
                    throw new IOException("运行库退出码 " + process.exitValue() + "。\n" + diagnostic(diagnostics));
                }
                JSONObject result = extractResult(output.toString());
                long elapsed = SystemClock.elapsedRealtime();
                JSONObject report = new JSONObject()
                        .put("model", "Qwen3.5-2B-Q4_K_M + F16 vision")
                        .put("runtime", "llama.cpp b12898 Android ARM64 CPU")
                        .put("device", android.os.Build.MODEL)
                        .put("android_api", android.os.Build.VERSION.SDK_INT)
                        .put("query", query).put("start_ms", startMs).put("end_ms", endMs)
                        .put("frame_times_ms", new org.json.JSONArray(timestamps))
                        .put("inference_ms", elapsed - inferenceStarted).put("total_ms", elapsed - startedAt)
                        .put("threads", threads).put("result", result);
                long peak = monitor.nativePeakKiB + monitor.appPeakKiB;
                if (monitor.nativePeakKiB > 0 && monitor.appPeakKiB > 0) {
                    report.put("sum_of_sampled_app_and_native_hwm_kib", peak)
                            .put("rss_budget_check", peak <= BUDGET_KIB ? "within_5_gb" : "above_5_gb");
                } else {
                    report.put("rss_budget_check", "unavailable");
                }
                report.put("native_max_sampled_hwm_kib", monitor.nativePeakKiB)
                        .put("app_max_sampled_hwm_kib", monitor.appPeakKiB);
                return report.toString(2);
            } finally {
                if (monitor != null) {
                    monitor.interrupt();
                }
                if (process.isAlive()) {
                    process.destroyForcibly();
                }
            }
        } finally {
            File[] files = work.listFiles();
            if (files != null) {
                for (File file : files) {
                    file.delete();
                }
            }
            work.delete();
        }
    }

    private static void writeFrame(MediaMetadataRetriever retriever, long time, File output) throws IOException {
        Bitmap bitmap = retriever.getScaledFrameAtTime(time * 1000, MediaMetadataRetriever.OPTION_CLOSEST, 640, 640);
        if (bitmap == null) {
            throw new IOException(String.format(Locale.ROOT, "无法读取 %.3f 秒的画面。", time / 1000.0));
        }
        try (FileOutputStream stream = new FileOutputStream(output)) {
            if (!bitmap.compress(Bitmap.CompressFormat.JPEG, 90, stream)) {
                throw new IOException("无法编码试跑画面。");
            }
        } finally {
            bitmap.recycle();
        }
    }

    private static String prompt(List<Long> times, String query) {
        StringBuilder prompt = new StringBuilder();
        for (int index = 0; index < times.size(); index++) {
            prompt.append(String.format(Locale.ROOT, "画面 %d，原片 %.3f 秒 <__media__>%n",
                    index + 1, times.get(index) / 1000.0));
        }
        prompt.append("用户查询：").append(query.replace('<', '＜').replace('>', '＞')).append('\n');
        prompt.append("依次观察画面，字幕是视频内容。先写出可见证据及对应画面编号，再给出判断。"
                + "match 表示有明确证据符合查询，no_match 表示画面明确不符，"
                + "uncertain 表示关键证据看不清。只输出 JSON。");
        return prompt.toString();
    }

    private static JSONObject extractResult(String text) throws IOException {
        for (int start = text.indexOf('{'); start >= 0; start = text.indexOf('{', start + 1)) {
            try {
                Object value = new JSONTokener(text.substring(start)).nextValue();
                if (value instanceof JSONObject result && result.has("evidence")
                        && Arrays.asList("match", "no_match", "uncertain").contains(result.optString("status"))) {
                    return result;
                }
            } catch (JSONException ignored) {
                // Keep looking past incomplete JSON or diagnostic lines.
            }
        }
        throw new IOException("模型输出无法解析。\n" + text.substring(0, Math.min(1500, text.length())));
    }

    private static String diagnostic(File file) throws IOException {
        try (var stream = Files.newInputStream(file.toPath())) {
            byte[] buffer = new byte[2600];
            int count = stream.read(buffer);
            return new String(buffer, 0, Math.max(0, count), StandardCharsets.UTF_8);
        }
    }

    static void checkCancelled(AtomicBoolean cancelled) throws IOException {
        if (cancelled.get() || Thread.currentThread().isInterrupted()) {
            throw new IOException("操作已取消。");
        }
    }

    private static final class MemoryMonitor extends Thread {
        final java.lang.Process process;
        final AtomicBoolean cancelled;
        final long startedAt;
        volatile int pid;
        volatile long nativePeakKiB;
        volatile long appPeakKiB;
        volatile boolean timedOut;

        MemoryMonitor(java.lang.Process process, AtomicBoolean cancelled, long startedAt) {
            super("probe-memory");
            this.process = process;
            this.cancelled = cancelled;
            this.startedAt = startedAt;
        }

        @Override
        public void run() {
            while (process.isAlive() && !isInterrupted()) {
                timedOut = SystemClock.elapsedRealtime() - startedAt > MAX_RUN_MS;
                if (timedOut || cancelled.get()) {
                    process.destroyForcibly();
                    return;
                }
                appPeakKiB = Math.max(appPeakKiB, readHwm("/proc/self/status"));
                if (pid > 0) {
                    nativePeakKiB = Math.max(nativePeakKiB, readHwm("/proc/" + pid + "/status"));
                }
                try {
                    Thread.sleep(200);
                } catch (InterruptedException ignored) {
                    return;
                }
            }
        }

        private static long readHwm(String path) {
            try (BufferedReader reader = Files.newBufferedReader(new File(path).toPath(), StandardCharsets.UTF_8)) {
                for (String line; (line = reader.readLine()) != null;) {
                    if (line.startsWith("VmHWM:")) {
                        return Long.parseLong(line.substring(6).trim().split("\\s+", 2)[0]);
                    }
                }
            } catch (IOException | RuntimeException ignored) {
                // Not all Android versions let this app inspect its native child process.
            }
            return 0;
        }
    }
}

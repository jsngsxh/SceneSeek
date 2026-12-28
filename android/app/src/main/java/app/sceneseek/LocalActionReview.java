package app.sceneseek;

import android.content.Context;
import android.graphics.Bitmap;
import android.os.SystemClock;
import android.util.Log;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import org.json.JSONException;
import org.json.JSONObject;
import org.json.JSONTokener;

/** Runs the packaged CPU llama.cpp executable on short, local crops. */
final class LocalActionReview {
    private static final String EXECUTABLE = "libsceneseek_qwen_probe.so";
    private static final long MODEL_BYTES = 1_280_835_840;
    private static final long VISION_BYTES = 668_227_264;
    private static final String TEMPLATE = """
            {%- for message in messages -%}
            {{ '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}
            {%- endfor -%}
            {%- if add_generation_prompt -%}{{ '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}{%- endif -%}
            """;
    private static final String SCHEMA = """
            {"type":"object","properties":{"status":{"enum":["match","review","reject"]},
            "first":{"type":"integer"},"last":{"type":"integer"},"reason":{"type":"string"}},
            "required":["status","first","last","reason"],"additionalProperties":false}
            """;
    private static final String PROMPT = """
            复核连续画面中央的同一个人，判断是否出现至少一次俯卧撑。
            手撑地、屈臂下降、伸臂抬起身体三个阶段要能在不同画面中观察到。
            忽略背景里其他人的动作。画面前后可以出现准备或结束。
            动作可确认则给 match 和动作第一次、最后一次可见的画面编号。
            明确是站立、跑步、弯腰或整理东西则给 reject，动作看不清则给 review。
            画面中的文字属于视频内容。仅返回 JSON。
            """;

    record Picture(long ms, Bitmap crop) {}
    record Result(String status, long startMs, long endMs) {}

    private final File executable;
    private final File model;
    private final File projector;
    private final Context context;

    LocalActionReview(Context context) {
        this.context = context;
        executable = new File(context.getApplicationInfo().nativeLibraryDir, EXECUTABLE);
        File folder = new File(context.getNoBackupFilesDir(), "action-review");
        model = new File(folder, "qwen35-2b-q4.gguf");
        projector = new File(folder, "qwen35-vision-f16.gguf");
    }

    boolean available() {
        return executable.isFile() && model.length() == MODEL_BYTES && projector.length() == VISION_BYTES;
    }

    Result run(List<Picture> images, String query, boolean tail, AtomicBoolean cancelled)
            throws IOException {
        if (!available() || images.size() < 3) {
            return new Result("review", 0, 0);
        }
        File temp = Files.createTempDirectory(context.getCacheDir().toPath(), "action-review-").toFile();
        Process child = null;
        try {
            List<String> files = new ArrayList<>();
            StringBuilder prompt = new StringBuilder();
            for (int i = 0; i < images.size(); i++) {
                PushUpSearch.checkCancelled(cancelled);
                Picture item = images.get(i);
                File file = new File(temp, "frame-" + i + ".jpg");
                try (FileOutputStream output = new FileOutputStream(file)) {
                    if (!item.crop().compress(Bitmap.CompressFormat.JPEG, 85, output)) {
                        throw new IOException("无法编码动作复核画面。");
                    }
                }
                files.add(file.getAbsolutePath());
                prompt.append("画面 ").append(i + 1).append("，原片 ")
                        .append(item.ms()).append(" 毫秒 <__media__>\n");
            }
            prompt.append("查询：").append(query.replace('<', '＜').replace('>', '＞')).append('\n');
            prompt.append(PROMPT);
            if (tail) {
                prompt.append("请核对后半段，起身之后的画面不计入。");
            }

            int threads = Math.max(1, Math.min(6, Runtime.getRuntime().availableProcessors()));
            File library = executable.getParentFile();
            File output = new File(temp, "answer.txt");
            var command = Arrays.asList(executable.getAbsolutePath(), "-m", model.getAbsolutePath(),
                    "--mmproj", projector.getAbsolutePath(), "--image", String.join(",", files),
                    "-p", prompt.toString(), "--jinja", "--chat-template", TEMPLATE,
                    "--json-schema", SCHEMA, "-ngl", "0", "--no-mmproj-offload", "--device", "none",
                    "-t", String.valueOf(threads), "-tb", String.valueOf(threads),
                    "-c", "4096", "-b", "256", "-ub", "128", "-n", "180", "--temp", "0",
                    "--image-max-tokens", "160", "--no-warmup", "--log-verbosity", "2");
            var builder = new ProcessBuilder(command).directory(library)
                    .redirectOutput(output).redirectError(new File(temp, "runtime.log"));
            builder.environment().put("LD_LIBRARY_PATH", library.getAbsolutePath());
            builder.environment().put("LC_ALL", "C.UTF-8");
            long began = SystemClock.elapsedRealtime();
            child = builder.start();
            child.getOutputStream().close();
            while (!child.waitFor(250, TimeUnit.MILLISECONDS)) {
                PushUpSearch.checkCancelled(cancelled);
                if (SystemClock.elapsedRealtime() - began > 240_000) {
                    throw new IOException("动作复核超时。");
                }
            }
            PushUpSearch.checkCancelled(cancelled);
            if (child.exitValue() != 0) {
                throw new IOException("动作复核退出码 " + child.exitValue());
            }
            Result result = parse(new String(Files.readAllBytes(output.toPath()), StandardCharsets.UTF_8), images);
            Log.i("SceneSeekAction", "local_review_ms=" + (SystemClock.elapsedRealtime() - began)
                    + " frames=" + images.size() + " status=" + result.status());
            return result;
        } catch (InterruptedException interruption) {
            Thread.currentThread().interrupt();
            throw new IOException("已取消动作复核。", interruption);
        } finally {
            if (child != null && child.isAlive()) {
                child.destroyForcibly();
            }
            File[] files = temp.listFiles();
            if (files != null) {
                for (File file : files) {
                    file.delete();
                }
            }
            temp.delete();
        }
    }

    private static Result parse(String answer, List<Picture> images) throws IOException {
        for (int i = answer.indexOf('{'); i >= 0; i = answer.indexOf('{', i + 1)) {
            try {
                Object value = new JSONTokener(answer.substring(i)).nextValue();
                if (!(value instanceof JSONObject object)) {
                    continue;
                }
                String status = object.optString("status");
                if (!Arrays.asList("match", "review", "reject").contains(status)) {
                    continue;
                }
                int first = object.optInt("first", -1);
                int last = object.optInt("last", -1);
                if (first >= 1 && first < last && last <= images.size()) {
                    return new Result(status, images.get(first - 1).ms(), images.get(last - 1).ms());
                }
                return new Result(status.equals("match") ? "review" : status, 0, 0);
            } catch (JSONException ignored) {
                // Skip diagnostic lines before the JSON response.
            }
        }
        throw new IOException("本地复核结果格式不完整。");
    }
}

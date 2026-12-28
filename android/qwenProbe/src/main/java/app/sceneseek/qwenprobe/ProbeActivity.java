package app.sceneseek.qwenprobe;

import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Intent;
import android.database.Cursor;
import android.graphics.Color;
import android.graphics.Typeface;
import android.media.MediaMetadataRetriever;
import android.net.Uri;
import android.os.Bundle;
import android.os.StatFs;
import android.provider.OpenableColumns;
import android.text.InputFilter;
import android.text.InputType;
import android.view.View;
import android.view.WindowManager;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.Spinner;
import android.widget.TextView;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

public final class ProbeActivity extends Activity {
    private static final int PICK_MODEL = 11;
    private static final int PICK_PROJECTOR = 12;
    private static final int PICK_VIDEO = 13;
    private static final int[] FRAME_COUNTS = {4, 8, 12};
    private static final int INK = Color.rgb(27, 45, 46);
    private static final ModelFile MODEL = new ModelFile("qwen35-2b-q4.gguf", 1_280_835_840L,
            "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223");
    private static final ModelFile PROJECTOR = new ModelFile("qwen35-vision-f16.gguf", 668_227_264L,
            "7035e9cb8d7c6a9681d07eef9a364783e86ea4cd73faab2eabb4f43a101830c7");

    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private AtomicBoolean operation;
    private Button modelButton;
    private Button projectorButton;
    private Button videoButton;
    private Button runButton;
    private Button cancelButton;
    private Button copyButton;
    private TextView status;
    private TextView sourceLabel;
    private TextView reportView;
    private EditText fromField;
    private EditText toField;
    private EditText queryField;
    private Spinner frameCount;
    private ProgressBar progress;
    private Uri source;
    private long durationMs;

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        buildScreen();
        if (saved != null) {
            queryField.setText(saved.getString("query", ""));
            reportView.setText(saved.getString("report", ""));
            String previous = saved.getString("source");
            if (previous != null) {
                selectVideo(Uri.parse(previous), saved.getString("from"), saved.getString("to"));
            }
        }
        render();
    }

    private void buildScreen() {
        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.setBackgroundColor(Color.rgb(246, 249, 247));
        LinearLayout content = new LinearLayout(this);
        content.setOrientation(LinearLayout.VERTICAL);
        content.setPadding(dp(20), dp(20), dp(20), dp(24));
        scroll.addView(content);
        setContentView(scroll);

        addText(content, "SceneSeek 离线试跑", 25, true);
        addText(content, "Qwen3.5 2B · Android ARM64 CPU", 15, false);
        modelButton = addButton(content, "导入模型权重", () -> pick(PICK_MODEL));
        projectorButton = addButton(content, "导入视觉文件", () -> pick(PICK_PROJECTOR));
        videoButton = addButton(content, "选择本机视频", () -> pick(PICK_VIDEO));
        sourceLabel = addText(content, "选择视频后，填写待核对区间。", 14, false);
        LinearLayout range = new LinearLayout(this);
        range.setOrientation(LinearLayout.HORIZONTAL);
        content.addView(range);
        fromField = new EditText(this);
        toField = new EditText(this);
        rangeField(range, fromField, "起点（秒）");
        rangeField(range, toField, "终点（秒）");

        frameCount = new Spinner(this);
        ArrayAdapter<String> choices = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item,
                new String[] {"4 帧", "8 帧", "12 帧"});
        choices.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        frameCount.setAdapter(choices);
        frameCount.setSelection(1);
        content.addView(frameCount, new LinearLayout.LayoutParams(-1, dp(48)));
        queryField = new EditText(this);
        queryField.setHint("例如：画面中有没有看到太阳？");
        queryField.setFilters(new InputFilter[] {new InputFilter.LengthFilter(240)});
        queryField.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE);
        queryField.setMaxLines(3);
        content.addView(queryField, new LinearLayout.LayoutParams(-1, -2));
        runButton = addButton(content, "开始离线试跑", this::startProbe);
        cancelButton = addButton(content, "取消", () -> {
            if (operation != null) {
                operation.set(true);
                status.setText("正在取消…");
                render();
            }
        });
        progress = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        progress.setIndeterminate(true);
        content.addView(progress, new LinearLayout.LayoutParams(-1, dp(12)));
        status = addText(content, "从文件中导入模型和视觉文件。", 14, false);
        status.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        copyButton = addButton(content, "复制测试报告", () -> {
            ClipboardManager clipboard = getSystemService(ClipboardManager.class);
            clipboard.setPrimaryClip(ClipData.newPlainText("SceneSeek 试跑报告", reportView.getText()));
            status.setText("报告已复制。");
        });
        reportView = addText(content, "", 13, false);
        reportView.setTextIsSelectable(true);
    }

    private TextView addText(LinearLayout parent, String text, int size, boolean bold) {
        TextView view = new TextView(this);
        view.setText(text);
        view.setTextColor(INK);
        view.setTextSize(size);
        view.setPadding(0, dp(5), 0, dp(5));
        if (bold) {
            view.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
        }
        parent.addView(view);
        return view;
    }

    private Button addButton(LinearLayout parent, String label, Runnable action) {
        Button button = new Button(this);
        button.setText(label);
        button.setTextColor(INK);
        button.setAllCaps(false);
        button.setOnClickListener(view -> action.run());
        parent.addView(button, new LinearLayout.LayoutParams(-1, dp(47)));
        return button;
    }

    private void rangeField(LinearLayout range, EditText field, String label) {
        field.setHint(label);
        field.setContentDescription(label);
        field.setInputType(InputType.TYPE_CLASS_NUMBER | InputType.TYPE_NUMBER_FLAG_DECIMAL);
        field.setFilters(new InputFilter[] {new InputFilter.LengthFilter(12)});
        range.addView(field, new LinearLayout.LayoutParams(0, dp(48), 1));
    }

    private int dp(int value) {
        return Math.round(getResources().getDisplayMetrics().density * value);
    }

    private void pick(int request) {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT)
                .setType(request == PICK_VIDEO ? "video/*" : "*/*")
                .addCategory(Intent.CATEGORY_OPENABLE);
        intent.putExtra(Intent.EXTRA_LOCAL_ONLY, true);
        startActivityForResult(intent, request);
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (result != RESULT_OK || data == null || data.getData() == null) {
            return;
        }
        Uri selected = data.getData();
        if (request == PICK_VIDEO) {
            try {
                getContentResolver().takePersistableUriPermission(selected, Intent.FLAG_GRANT_READ_URI_PERMISSION);
            } catch (SecurityException ignored) {
                // Some file providers only grant access for this session.
            }
            selectVideo(selected, null, null);
        } else if (request == PICK_MODEL || request == PICK_PROJECTOR) {
            ModelFile wanted = request == PICK_MODEL ? MODEL : PROJECTOR;
            submit("正在校验并保存模型文件…", cancelled -> {
                importFile(selected, wanted, cancelled);
                complete("模型文件已导入。", null);
            });
        }
    }

    private void selectVideo(Uri selected, String savedFrom, String savedTo) {
        submit("正在读取视频…", cancelled -> {
            long length;
            try (MediaMetadataRetriever media = new MediaMetadataRetriever()) {
                media.setDataSource(this, selected);
                String millis = media.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION);
                length = millis == null ? 0 : Long.parseLong(millis);
                if (length <= 0 || !"yes".equals(media.extractMetadata(MediaMetadataRetriever.METADATA_KEY_HAS_VIDEO))) {
                    throw new IOException("文件没有可读取的视频轨道。");
                }
            }
            String display = "本机视频";
            try (Cursor details = getContentResolver().query(selected, new String[] {OpenableColumns.DISPLAY_NAME},
                    null, null, null)) {
                if (details != null && details.moveToFirst() && !details.isNull(0)) {
                    display = details.getString(0);
                }
            }
            ProbeRunner.checkCancelled(cancelled);
            String title = display;
            runOnUiThread(() -> {
                if (isDestroyed()) {
                    return;
                }
                source = selected;
                durationMs = length;
                sourceLabel.setText(title + " · " + seconds(length) + " 秒");
                fromField.setText(savedFrom == null ? "0" : savedFrom);
                toField.setText(savedTo == null ? seconds(Math.min(10_000, length)) : savedTo);
            });
            complete("请填写要核对的区间和中文查询。", null);
        });
    }

    private void importFile(Uri uri, ModelFile wanted, AtomicBoolean cancelled)
            throws IOException, NoSuchAlgorithmException {
        File destination = modelPath(wanted);
        File parent = destination.getParentFile();
        if (!parent.isDirectory() && !parent.mkdirs()) {
            throw new IOException("无法创建应用模型目录。");
        }
        if (new StatFs(parent.getPath()).getAvailableBytes() < wanted.bytes + 32 * 1024 * 1024L) {
            throw new IOException("手机存储空间不足，无法导入这一份模型。");
        }
        File staged = File.createTempFile("import-", ".part", parent);
        try {
            long total = 0;
            long updatedAt = 0;
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            byte[] buffer = new byte[1024 * 1024];
            try (InputStream source = getContentResolver().openInputStream(uri);
                    FileOutputStream target = new FileOutputStream(staged)) {
                if (source == null) {
                    throw new IOException("无法打开所选文件。");
                }
                for (int quantity; (quantity = source.read(buffer)) != -1;) {
                    ProbeRunner.checkCancelled(cancelled);
                    total += quantity;
                    if (total > wanted.bytes) {
                        throw new IOException("文件大小不符，请检查模型文件和视觉文件是否选反。");
                    }
                    digest.update(buffer, 0, quantity);
                    target.write(buffer, 0, quantity);
                    if (total - updatedAt >= 32 * 1024 * 1024L) {
                        updatedAt = total;
                        showProgress("正在导入 " + total * 100 / wanted.bytes + "%");
                    }
                }
            }
            if (total != wanted.bytes || !MessageDigest.isEqual(digest.digest(), wanted.checksum())) {
                throw new IOException("文件校验失败，请选择本次试跑提供的原始文件。");
            }
            ProbeRunner.checkCancelled(cancelled);
            Files.move(staged.toPath(), destination.toPath(), StandardCopyOption.REPLACE_EXISTING);
        } finally {
            Files.deleteIfExists(staged.toPath());
        }
    }

    private void startProbe() {
        String query = queryField.getText().toString().trim();
        if (query.isEmpty()) {
            queryField.setError("请输入要查找的内容。");
            return;
        }
        long start;
        long end;
        try {
            start = millis(fromField);
            end = millis(toField);
            if (start < 0 || end <= start || end > durationMs) {
                throw new IllegalArgumentException();
            }
        } catch (IllegalArgumentException error) {
            toField.setError("区间必须在原片内，终点大于起点。");
            return;
        }
        Uri selected = source;
        int count = FRAME_COUNTS[frameCount.getSelectedItemPosition()];
        reportView.setText("");
        submit("正在准备试跑…", cancelled -> {
            String report = ProbeRunner.run(this, modelPath(MODEL), modelPath(PROJECTOR), selected, start, end,
                    count, query, cancelled, this::showProgress);
            complete("试跑完成，可以复制报告。", report);
        });
    }

    private static long millis(EditText field) {
        double value = Double.parseDouble(field.getText().toString().trim());
        if (!Double.isFinite(value)) {
            throw new IllegalArgumentException();
        }
        return Math.round(value * 1000);
    }

    private static String seconds(long millis) {
        return String.format(Locale.ROOT, "%.3f", millis / 1000.0);
    }

    private File modelPath(ModelFile model) {
        return new File(new File(getNoBackupFilesDir(), "probe-models"), model.name);
    }

    private boolean ready(ModelFile model) {
        File file = modelPath(model);
        return file.isFile() && file.length() == model.bytes;
    }

    private void submit(String label, Work work) {
        if (operation != null) {
            return;
        }
        AtomicBoolean cancelled = new AtomicBoolean();
        operation = cancelled;
        status.setText(label);
        render();
        worker.execute(() -> {
            try {
                work.perform(cancelled);
            } catch (Exception error) {
                String message = error.getMessage() == null ? error.getClass().getSimpleName() : error.getMessage();
                complete(cancelled.get() ? "操作已取消。" : message, null);
            }
        });
    }

    private void showProgress(String message) {
        runOnUiThread(() -> {
            if (!isDestroyed() && operation != null && !operation.get()) {
                status.setText(message);
            }
        });
    }

    private void complete(String message, String report) {
        runOnUiThread(() -> {
            if (isDestroyed()) {
                return;
            }
            operation = null;
            status.setText(message);
            if (report != null) {
                reportView.setText(report);
            }
            render();
        });
    }

    private void render() {
        boolean busy = operation != null;
        boolean modelReady = ready(MODEL);
        boolean projectorReady = ready(PROJECTOR);
        modelButton.setText(modelReady ? "模型权重已导入" : "导入 Qwen3.5-2B 模型文件");
        projectorButton.setText(projectorReady ? "视觉文件已导入" : "导入 mmproj 视觉文件");
        for (View control : new View[]{modelButton, projectorButton, videoButton, fromField,
                toField, frameCount, queryField}) {
            control.setEnabled(!busy);
        }
        runButton.setEnabled(!busy && source != null && modelReady && projectorReady
                && ProbeRunner.runtimeAvailable(this));
        copyButton.setVisibility(reportView.length() == 0 ? View.GONE : View.VISIBLE);
        cancelButton.setVisibility(busy ? View.VISIBLE : View.GONE);
        cancelButton.setEnabled(busy && !operation.get());
        progress.setVisibility(busy ? View.VISIBLE : View.GONE);
        if (busy) {
            getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        } else {
            getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        }
    }

    @Override
    protected void onSaveInstanceState(Bundle saved) {
        saved.putString("query", queryField.getText().toString());
        saved.putString("from", fromField.getText().toString());
        saved.putString("to", toField.getText().toString());
        saved.putString("report", reportView.getText().toString());
        if (source != null) {
            saved.putString("source", source.toString());
        }
        super.onSaveInstanceState(saved);
    }

    @Override
    protected void onDestroy() {
        if (operation != null) {
            operation.set(true);
        }
        worker.shutdownNow();
        super.onDestroy();
    }

    private interface Work {
        void perform(AtomicBoolean cancelled) throws Exception;
    }

    private record ModelFile(String name, long bytes, String sha256) {
        byte[] checksum() {
            byte[] buffer = new byte[sha256.length() / 2];
            for (int index = 0; index < buffer.length; index++) {
                buffer[index] = (byte) Integer.parseInt(sha256.substring(index * 2, index * 2 + 2), 16);
            }
            return buffer;
        }
    }
}

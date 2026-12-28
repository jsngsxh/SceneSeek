package app.sceneseek;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.res.ColorStateList;
import android.database.Cursor;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
import android.media.MediaMetadataRetriever;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.MediaStore;
import android.provider.OpenableColumns;
import android.text.InputType;
import android.text.InputFilter;
import android.text.TextUtils;
import android.util.Log;
import android.view.Gravity;
import android.view.View;
import android.view.inputmethod.EditorInfo;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.TextView;
import androidx.media3.common.AudioAttributes;
import androidx.media3.common.MediaItem;
import androidx.media3.common.PlaybackException;
import androidx.media3.common.Player;
import androidx.media3.common.util.UnstableApi;
import androidx.media3.exoplayer.ExoPlayer;
import androidx.media3.exoplayer.SeekParameters;
import androidx.media3.ui.PlayerView;
import java.io.IOException;
import java.math.BigDecimal;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

@UnstableApi
public final class MainActivity extends Activity {
    private static final String TAG = "SceneSeek";
    private static final int PICK_VIDEO = 10;
    private static final long VLOG_START_MS = 81_031;
    private static final long VLOG_END_MS = 99_636;
    private static final long NUDGE_MS = 100;
    private static final int BACKGROUND = 0xFF0F1319;
    private static final int CARD = 0xFF1A222B;
    private static final int BORDER = 0xFF31404D;
    private static final int TEXT = 0xFFF0F5F7;
    private static final int MUTED = 0xFFACBCC9;
    private static final int ACCENT = 0xFF9EEADB;
    private static final int DARK_INK = 0xFF10302B;
    private static final int ERROR = 0xFFFFB7AC;

    private final Handler main = new Handler(Looper.getMainLooper());
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final Runnable taskObserver = this::showTask;
    private ExoPlayer player;
    private PlayerView playerView;
    private ScrollView scroll;
    private View emptyPreview;
    private TextView playbackTime;
    private TextView fileName;
    private TextView sourceTime;
    private TextView clipDuration;
    private TextView status;
    private TextView startValue;
    private TextView endValue;
    private TextView editorTitle;
    private LinearLayout editor;
    private LinearLayout searchCard;
    private LinearLayout resultList;
    private EditText queryField;
    private Button searchButton;
    private Button cancelSearchButton;
    private Button cancelExportButton;
    private TextView searchStatus;
    private ProgressBar searchProgress;
    private SeekBar startBar;
    private SeekBar endBar;
    private Button pickButton;
    private Button presetButton;
    private Button playButton;
    private Button exportButton;
    private Button openButton;
    private ProgressBar progressBar;
    private final Button[] nudges = new Button[4];
    private final List<OfflineSearch.Clip> hits = new ArrayList<>();
    private final List<TextView> hitTimes = new ArrayList<>();
    private final List<Button> hitButtons = new ArrayList<>();

    private Uri source;
    private Uri lastSaved;
    private long durationMs;
    private long startMs;
    private long endMs;
    private long previewStart = -1;
    private long previewEnd = -1;
    private boolean playerHasMedia;
    private boolean loading;
    private boolean exporting;
    private boolean dragging;
    private boolean foreground;
    private boolean searching;
    private int appliedJobId;
    private int ignoredJobId;
    private OfflineSearch.Clip activeHit;

    private final Runnable playbackTick = new Runnable() {
        @Override
        public void run() {
            updatePlayback();
            main.postDelayed(this, 150);
        }
    };

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        buildScreen();
        player = new ExoPlayer.Builder(this).build();
        player.setAudioAttributes(AudioAttributes.DEFAULT, true);
        player.setSeekParameters(SeekParameters.EXACT);
        playerView.setPlayer(player);
        player.addListener(new Player.Listener() {
            @Override
            public void onEvents(Player ignored, Player.Events events) {
                updatePlayback();
            }

            @Override
            public void onPlayerError(PlaybackException error) {
                Log.w(TAG, "Preview error", error);
                playerHasMedia = false;
                if (!exporting) {
                    setStatus("预览失败，可以重试播放或更换视频。", true);
                }
            }
        });
        renderControls();
        if (saved != null) {
            queryField.setText(saved.getString("query", ""));
        }
        if (saved != null && saved.getString("saved_clip") != null) {
            lastSaved = Uri.parse(saved.getString("saved_clip"));
        }
        if (saved != null && MediaTaskService.latest() != null) {
            ignoredJobId = saved.getInt("ignored_job");
        }
        if (saved != null && saved.getString("source") != null) {
            loadSource(Uri.parse(saved.getString("source")), saved.getLong("start"), saved.getLong("end", -1));
        } else {
            MediaTaskService.Job job = MediaTaskService.latest();
            if (job != null) {
                MediaTaskService.Job searchJob = MediaTaskService.latestSearch();
                if (searchJob != null && job.source.equals(searchJob.source)) {
                    queryField.setText(searchJob.query);
                }
                loadSource(job.source, job.firstMs, job.isSearch() ? -1 : job.endMs);
            }
        }
    }

    private void buildScreen() {
        scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.setClipToPadding(false);
        scroll.setBackgroundColor(BACKGROUND);
        LinearLayout root = column();
        root.setPadding(dp(18), dp(14), dp(18), dp(24));
        scroll.addView(root, new ScrollView.LayoutParams(-1, -2));
        setContentView(scroll);

        LinearLayout header = row();
        ImageView mark = new ImageView(this);
        mark.setImageResource(R.drawable.ic_sceneseek);
        header.addView(mark, new LinearLayout.LayoutParams(dp(44), dp(44)));
        LinearLayout titles = column();
        LinearLayout.LayoutParams titleParams = new LinearLayout.LayoutParams(0, -2, 1);
        titleParams.setMarginStart(dp(12));
        header.addView(titles, titleParams);
        titles.addView(label("SceneSeek", 24, TEXT, true));
        titles.addView(label("一句话找视频片段", 13, MUTED, false));
        root.addView(header, new LinearLayout.LayoutParams(-1, -2));

        FrameLayout screen = new FrameLayout(this);
        screen.setBackground(shape(0xFF090D12, 17, BORDER));
        screen.setClipToOutline(true);
        root.addView(screen, spaced(-1, dp(197), 16));
        playerView = new PlayerView(this);
        playerView.setUseController(false);
        playerView.setShutterBackgroundColor(0xFF090D12);
        playerView.setVisibility(View.INVISIBLE);
        screen.addView(playerView, new FrameLayout.LayoutParams(-1, -1));
        TextView empty = label("选择视频后在这里预览", 15, MUTED, false);
        empty.setGravity(Gravity.CENTER);
        emptyPreview = empty;
        screen.addView(empty, new FrameLayout.LayoutParams(-1, -1));

        playbackTime = label("", 13, MUTED, false);
        playbackTime.setTypeface(Typeface.MONOSPACE);
        playbackTime.setGravity(Gravity.END);
        root.addView(playbackTime, spaced(-1, -2, 5));

        LinearLayout sourceRow = row();
        LinearLayout info = column();
        sourceRow.addView(info, new LinearLayout.LayoutParams(0, -2, 1));
        fileName = label("尚未导入视频", 15, TEXT, true);
        fileName.setSingleLine(true);
        fileName.setEllipsize(TextUtils.TruncateAt.END);
        info.addView(fileName);
        sourceTime = label("搜索和剪辑均在手机上运行", 12, MUTED, false);
        info.addView(sourceTime);
        pickButton = button("从相册选视频", ACCENT, DARK_INK, Color.TRANSPARENT);
        pickButton.setOnClickListener(view -> pickVideo());
        sourceRow.addView(pickButton, new LinearLayout.LayoutParams(-2, dp(48)));
        root.addView(sourceRow, spaced(-1, -2, 9));

        addSearchPanel(root);
        editor = column();
        editor.setPadding(dp(12), dp(11), dp(12), dp(9));
        editor.setBackground(shape(CARD, 15, BORDER));
        root.addView(editor, spaced(-1, -2, 14));
        LinearLayout rangeTitle = row();
        editorTitle = label("剪辑区间", 16, TEXT, true);
        rangeTitle.addView(editorTitle, new LinearLayout.LayoutParams(0, -2, 1));
        clipDuration = label("", 13, ACCENT, true);
        rangeTitle.addView(clipDuration);
        editor.addView(rangeTitle, spaced(-1, -2, 0));
        presetButton = button("载入 Vlog 测试区间", 0xFF253731, ACCENT, 0xFF47645F);
        presetButton.setOnClickListener(view -> {
            activeHit = null;
            startMs = VLOG_START_MS;
            endMs = VLOG_END_MS;
            syncRange();
            showSourceAt(startMs);
            setStatus("已载入预设时码。可以播放并调整首尾。", false);
        });
        editor.addView(presetButton, spaced(-1, dp(44), 9));
        addBoundary(true);
        addBoundary(false);

        LinearLayout actions = row();
        playButton = button("播放片段", CARD, TEXT, BORDER);
        playButton.setOnClickListener(view -> playSelected());
        actions.addView(playButton, new LinearLayout.LayoutParams(0, dp(49), 1));
        exportButton = button("导出 MP4", ACCENT, DARK_INK, Color.TRANSPARENT);
        exportButton.setOnClickListener(view -> exportSelected());
        LinearLayout.LayoutParams exportParams = new LinearLayout.LayoutParams(0, dp(49), 1);
        exportParams.setMarginStart(dp(10));
        actions.addView(exportButton, exportParams);
        editor.addView(actions, spaced(-1, -2, 8));

        progressBar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        progressBar.setMax(100);
        root.addView(progressBar, spaced(-1, dp(12), 8));
        status = label("", 14, MUTED, false);
        status.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        root.addView(status, spaced(-1, -2, 9));
        cancelExportButton = button("取消导出", CARD, TEXT, BORDER);
        cancelExportButton.setOnClickListener(view -> MediaTaskService.cancel(this, MediaTaskService.latest()));
        root.addView(cancelExportButton, spaced(-1, dp(44), 5));
        openButton = button("打开已导出片段", CARD, TEXT, BORDER);
        openButton.setOnClickListener(view -> openSaved());
        root.addView(openButton, spaced(-1, dp(48), 8));
    }

    private void addSearchPanel(LinearLayout root) {
        searchCard = column();
        searchCard.setPadding(dp(12), dp(10), dp(12), dp(12));
        searchCard.setBackground(shape(CARD, 15, BORDER));
        root.addView(searchCard, spaced(-1, -2, 14));

        searchCard.addView(label("离线搜索", 16, TEXT, true));

        queryField = new EditText(this);
        queryField.setHint("例如：找出他吃饭的片段");
        queryField.setHintTextColor(MUTED);
        queryField.setTextColor(TEXT);
        queryField.setTextSize(15);
        queryField.setSingleLine(true);
        queryField.setPadding(dp(11), 0, dp(11), 0);
        queryField.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        queryField.setFilters(new InputFilter[] {new InputFilter.LengthFilter(300)});
        queryField.setImeOptions(EditorInfo.IME_ACTION_SEARCH);
        queryField.setBackground(shape(BACKGROUND, 10, BORDER));
        queryField.setOnEditorActionListener((view, action, event) -> {
            if (action == EditorInfo.IME_ACTION_SEARCH) {
                askToSearch();
                return true;
            }
            return false;
        });
        searchCard.addView(queryField, spaced(-1, dp(50), 8));
        searchButton = button("搜索", ACCENT, DARK_INK, Color.TRANSPARENT);
        searchButton.setOnClickListener(view -> askToSearch());
        searchCard.addView(searchButton, spaced(-1, dp(47), 8));
        searchProgress = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        searchProgress.setMax(100);
        searchCard.addView(searchProgress, spaced(-1, dp(12), 7));
        searchStatus = label("", 14, MUTED, false);
        searchStatus.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        searchCard.addView(searchStatus, spaced(-1, -2, 6));
        cancelSearchButton = button("取消搜索", CARD, TEXT, BORDER);
        cancelSearchButton.setOnClickListener(view -> MediaTaskService.cancel(this, MediaTaskService.latest()));
        searchCard.addView(cancelSearchButton, spaced(-1, dp(44), 5));
        resultList = column();
        searchCard.addView(resultList);
        setSearchStatus("", false);
    }

    private void askToSearch() {
        if (source == null || loading || exporting || searching) {
            return;
        }
        String query = queryField.getText().toString().trim();
        if (query.isEmpty()) {
            queryField.setError("请输入要找的内容。");
            return;
        }
        player.pause();
        clearHits();
        MediaTaskService.search(this, source, durationMs, query);
        requestTaskNotifications();
    }

    private void requestTaskNotifications() {
        if (Build.VERSION.SDK_INT >= 33
                && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
                && !getPreferences(MODE_PRIVATE).getBoolean("asked_for_task_notifications", false)) {
            getPreferences(MODE_PRIVATE).edit().putBoolean("asked_for_task_notifications", true).apply();
            requestPermissions(new String[] {Manifest.permission.POST_NOTIFICATIONS}, 11);
        }
    }

    private void showTask() {
        MediaTaskService.Job job = MediaTaskService.latest();
        if (loading || source == null || job == null || job.id <= ignoredJobId || !source.equals(job.source)) {
            return;
        }
        searching = job.isSearch() && !job.finished;
        exporting = !job.isSearch() && !job.finished;
        if (searching) {
            searchProgress.setIndeterminate(job.percent < 0);
            if (job.percent >= 0) {
                searchProgress.setProgress(job.percent);
            }
            setSearchStatus(job.message, false);
        } else if (exporting) {
            progressBar.setIndeterminate(job.percent < 0);
            if (job.percent >= 0) {
                progressBar.setProgress(job.percent);
            }
            setStatus(job.message, false);
        } else if (appliedJobId != job.id) {
            appliedJobId = job.id;
            if (job.isSearch()) {
                finishSearch(job);
            } else {
                lastSaved = job.saved;
                setStatus(job.message, job.error);
                if (foreground) {
                    showSourceAt(startMs);
                }
            }
        }
        renderControls();
    }

    private void finishSearch(MediaTaskService.Job job) {
        if (job.clips == null) {
            setSearchStatus(job.message, job.error);
            return;
        }
        clearHits();
        for (OfflineSearch.Clip clip : job.clips) {
            hits.add(new OfflineSearch.Clip(clip.startMs, clip.endMs, clip.needsReview, clip.reason));
        }
        buildHits();
        if (hits.isEmpty()) {
            setSearchStatus("没找到符合描述的片段。可以调整描述后再搜。", false);
            return;
        }
        long uncertain = hits.stream().filter(clip -> clip.needsReview).count();
        String result = "找到 " + hits.size() + " 段";
        if (uncertain != 0) {
            result += "，其中 " + uncertain + " 段待确认";
        }
        setSearchStatus(result, false);
    }

    private void clearHits() {
        activeHit = null;
        editorTitle.setText("剪辑区间");
        hits.clear();
        hitTimes.clear();
        hitButtons.clear();
        resultList.removeAllViews();
    }

    private void buildHits() {
        for (int index = 0; index < hits.size(); index++) {
            OfflineSearch.Clip clip = hits.get(index);
            LinearLayout card = column();
            card.setPadding(dp(10), dp(9), dp(10), dp(10));
            card.setBackground(shape(BACKGROUND, 11, BORDER));
            resultList.addView(card, spaced(-1, -2, 8));
            card.addView(label("片段 " + (index + 1) + (clip.needsReview ? " · 待确认" : ""),
                    14, clip.needsReview ? 0xFFF5CE86 : TEXT, true));
            TextView time = label(hitRange(clip), 14, ACCENT, false);
            time.setTypeface(Typeface.MONOSPACE);
            card.addView(time, spaced(-1, -2, 4));
            hitTimes.add(time);
            TextView reason = label(clip.reason, 13, MUTED, false);
            reason.setMaxLines(3);
            reason.setEllipsize(TextUtils.TruncateAt.END);
            card.addView(reason, spaced(-1, -2, 3));
            LinearLayout actions = row();
            addHitAction(actions, "预览", () -> {
                selectHit(clip);
                scroll.smoothScrollTo(0, 0);
                playSelected();
            });
            addHitAction(actions, "调整", () -> {
                selectHit(clip);
                showSourceAt(startMs);
                scrollToEditor();
            });
            addHitAction(actions, "导出", () -> {
                selectHit(clip);
                scrollToEditor();
                exportSelected();
            });
            card.addView(actions, spaced(-1, -2, 8));
        }
    }

    private void addHitAction(LinearLayout actions, String title, Runnable action) {
        Button control = button(title, CARD, TEXT, BORDER);
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(0, dp(44), 1);
        if (actions.getChildCount() > 0) {
            params.setMarginStart(dp(5));
        }
        control.setOnClickListener(view -> action.run());
        actions.addView(control, params);
        hitButtons.add(control);
    }

    private void selectHit(OfflineSearch.Clip clip) {
        activeHit = clip;
        long minimum = Math.min(200, durationMs);
        startMs = clamp(clip.startMs, 0, durationMs - minimum);
        endMs = clamp(clip.endMs, startMs + minimum, durationMs);
        syncRange();
        renderControls();
    }

    private void scrollToEditor() {
        scroll.post(() -> scroll.smoothScrollTo(0, editor.getTop()));
    }

    private String hitRange(OfflineSearch.Clip clip) {
        return formatTime(clip.startMs) + " – " + formatTime(clip.endMs);
    }

    private void setSearchStatus(String message, boolean error) {
        searchStatus.setText(message);
        searchStatus.setTextColor(error ? ERROR : MUTED);
        searchStatus.setVisibility(message.isEmpty() ? View.GONE : View.VISIBLE);
    }

    private void addBoundary(boolean isStart) {
        String title = isStart ? "起点" : "终点";
        LinearLayout line = row();
        line.addView(label(title, 14, TEXT, true), new LinearLayout.LayoutParams(dp(40), -2));
        TextView value = label("", 15, ACCENT, false);
        value.setTypeface(Typeface.MONOSPACE);
        value.setMinHeight(dp(44));
        value.setGravity(Gravity.CENTER_VERTICAL);
        value.setOnClickListener(view -> editBoundary(isStart));
        line.addView(value, new LinearLayout.LayoutParams(0, -2, 1));
        if (isStart) {
            startValue = value;
        } else {
            endValue = value;
        }
        int offset = isStart ? 0 : 2;
        for (int direction : new int[] {-1, 1}) {
            Button nudge = button(direction < 0 ? "−0.1" : "+0.1", 0xFF25303A, TEXT, BORDER);
            nudge.setTextSize(12);
            nudge.setPadding(0, 0, 0, 0);
            nudge.setContentDescription(title + (direction < 0 ? "减去" : "加上") + "零点一秒");
            nudge.setOnClickListener(view -> adjustBoundary(isStart, boundary(isStart) + direction * NUDGE_MS, true));
            LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(dp(49), dp(44));
            params.setMarginStart(dp(5));
            line.addView(nudge, params);
            nudges[offset++] = nudge;
        }
        editor.addView(line, spaced(-1, -2, 7));
        SeekBar bar = new SeekBar(this);
        bar.setContentDescription(title + "时间");
        bar.setProgressTintList(ColorStateList.valueOf(ACCENT));
        bar.setThumbTintList(ColorStateList.valueOf(ACCENT));
        bar.setProgressBackgroundTintList(ColorStateList.valueOf(BORDER));
        bar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar slider, int progress, boolean fromUser) {
                if (fromUser && durationMs > 0) {
                    long timeMs = Math.round((double) progress * durationMs / slider.getMax());
                    adjustBoundary(isStart, timeMs, !dragging);
                }
            }

            @Override
            public void onStartTrackingTouch(SeekBar slider) {
                dragging = true;
                player.pause();
            }

            @Override
            public void onStopTrackingTouch(SeekBar slider) {
                dragging = false;
                syncRange();
                showSourceAt(boundary(isStart));
            }
        });
        editor.addView(bar, new LinearLayout.LayoutParams(-1, dp(41)));
        if (isStart) {
            startBar = bar;
        } else {
            endBar = bar;
        }
    }

    private void pickVideo() {
        player.pause();
        if (Build.VERSION.SDK_INT >= 33) {
            try {
                Intent picker = new Intent(MediaStore.ACTION_PICK_IMAGES).setType("video/*");
                picker.putExtra(Intent.EXTRA_LOCAL_ONLY, true);
                startActivityForResult(picker, PICK_VIDEO);
                return;
            } catch (ActivityNotFoundException ignored) {
                // The system document picker below is available on older phones.
            }
        }
        Intent documents = new Intent(Intent.ACTION_OPEN_DOCUMENT).setType("video/*");
        documents.addCategory(Intent.CATEGORY_OPENABLE);
        documents.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
        documents.putExtra(Intent.EXTRA_LOCAL_ONLY, true);
        try {
            startActivityForResult(documents, PICK_VIDEO);
        } catch (ActivityNotFoundException failure) {
            setStatus("手机上没有可用的视频选择器。", true);
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == PICK_VIDEO && resultCode == RESULT_OK && data != null && data.getData() != null) {
            Uri selected = data.getData();
            try {
                getContentResolver().takePersistableUriPermission(selected, Intent.FLAG_GRANT_READ_URI_PERMISSION);
            } catch (SecurityException ignored) {
                // Some providers grant only session access.
            }
            lastSaved = null;
            MediaTaskService.Job job = MediaTaskService.latest();
            ignoredJobId = job == null ? 0 : job.id;
            MediaTaskService.forgetVideo();
            loadSource(selected, 0, -1);
        }
    }

    private void loadSource(Uri selected, long restoreStart, long restoreEnd) {
        loading = true;
        setStatus("正在读取视频…", false);
        renderControls();
        worker.execute(() -> {
            try (MediaMetadataRetriever metadata = new MediaMetadataRetriever()) {
                metadata.setDataSource(this, selected);
                String rawDuration = metadata.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION);
                String hasVideo = metadata.extractMetadata(MediaMetadataRetriever.METADATA_KEY_HAS_VIDEO);
                long length = rawDuration == null ? 0 : Long.parseLong(rawDuration);
                if (length <= 0 || !"yes".equals(hasVideo)) {
                    throw new IOException("视频轨道或时长不可用");
                }
                String name = displayName(selected);
                main.post(() -> {
                    if (isDestroyed()) {
                        return;
                    }
                    source = selected;
                    durationMs = length;
                    clearHits();
                    setSearchStatus("", false);
                    startMs = clamp(restoreStart, 0, length - Math.min(200, length));
                    endMs = restoreEnd < 0 ? length : clamp(restoreEnd, startMs + Math.min(200, length), length);
                    loading = false;
                    playerHasMedia = false;
                    fileName.setText(name);
                    sourceTime.setText(getString(R.string.source_duration, formatTime(length)));
                    syncRange();
                    showSourceAt(startMs);
                    setStatus("", false);
                    MediaTaskService.Job searchJob = MediaTaskService.latestSearch();
                    if (searchJob != null && searchJob != MediaTaskService.latest() && searchJob.finished
                            && searchJob.id > ignoredJobId && selected.equals(searchJob.source)) {
                        finishSearch(searchJob);
                    }
                    showTask();
                    renderControls();
                });
            } catch (IOException | RuntimeException failure) {
                Log.w(TAG, "Cannot read source video", failure);
                main.post(() -> {
                    if (!isDestroyed()) {
                        loading = false;
                        setStatus("无法读取所选视频。请选一个可在本机播放的视频。", true);
                        renderControls();
                    }
                });
            }
        });
    }

    private String displayName(Uri selected) {
        try (Cursor cursor = getContentResolver().query(selected, new String[] {OpenableColumns.DISPLAY_NAME},
                null, null, null)) {
            if (cursor != null && cursor.moveToFirst() && !cursor.isNull(0)) {
                return cursor.getString(0);
            }
        } catch (RuntimeException ignored) {
            // The picker may expose the video without a display name.
        }
        return "已导入视频";
    }

    private void playSelected() {
        if (source == null || loading || exporting || searching) {
            return;
        }
        if (playerHasMedia && previewStart == startMs && previewEnd == endMs) {
            if (player.getPlayWhenReady() && player.getPlaybackState() != Player.STATE_ENDED) {
                player.pause();
                return;
            }
            if (player.getPlaybackState() == Player.STATE_ENDED) {
                player.seekTo(0);
            }
        } else {
            previewStart = startMs;
            previewEnd = endMs;
            player.setMediaItem(MediaClips.interval(source, startMs, endMs));
            playerHasMedia = true;
            player.prepare();
        }
        setStatus("", false);
        player.play();
    }

    private void showSourceAt(long timeMs) {
        if (source == null || exporting) {
            return;
        }
        player.pause();
        long position = Math.min(timeMs, durationMs - 1);
        if (!playerHasMedia || previewStart >= 0) {
            previewStart = -1;
            previewEnd = -1;
            player.setMediaItem(MediaItem.fromUri(source), position);
            playerHasMedia = true;
            player.prepare();
        } else {
            player.seekTo(position);
        }
        updatePlayback();
    }

    private void updatePlayback() {
        if (player == null) {
            return;
        }
        boolean active = previewStart >= 0 && player.getPlayWhenReady()
                && player.getPlaybackState() != Player.STATE_ENDED;
        playButton.setText(active ? "暂停播放" : "播放片段");
        long position = previewStart < 0 ? player.getCurrentPosition()
                : Math.min(previewEnd, previewStart + player.getCurrentPosition());
        playbackTime.setText(source == null ? "" : "原片位置  " + formatTime(position));
    }

    private void adjustBoundary(boolean isStart, long requested, boolean seek) {
        long minimum = Math.min(200, durationMs);
        if (isStart) {
            startMs = clamp(requested, 0, endMs - minimum);
        } else {
            endMs = clamp(requested, startMs + minimum, durationMs);
        }
        syncRange();
        if (seek) {
            showSourceAt(boundary(isStart));
        }
    }

    private long boundary(boolean isStart) {
        return isStart ? startMs : endMs;
    }

    private void syncRange() {
        int steps = (int) Math.min(durationMs, 150_000);
        startBar.setMax(steps);
        endBar.setMax(steps);
        startBar.setProgress((int) Math.round((double) startMs * steps / durationMs));
        endBar.setProgress((int) Math.round((double) endMs * steps / durationMs));
        startValue.setText(formatTime(startMs));
        endValue.setText(formatTime(endMs));
        startValue.setContentDescription("输入起点时间，当前 " + formatTime(startMs));
        endValue.setContentDescription("输入终点时间，当前 " + formatTime(endMs));
        clipDuration.setText(String.format(Locale.ROOT, "%.3f 秒", (endMs - startMs) / 1000d));
        if (activeHit != null) {
            activeHit.startMs = startMs;
            activeHit.endMs = endMs;
            int index = hits.indexOf(activeHit);
            hitTimes.get(index).setText(hitRange(activeHit));
            editorTitle.setText("剪辑区间 · 片段 " + (index + 1));
        } else {
            editorTitle.setText("剪辑区间");
        }
    }

    private void editBoundary(boolean isStart) {
        EditText input = new EditText(this);
        input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        input.setSingleLine(true);
        input.setText(formatTime(boundary(isStart)));
        input.selectAll();
        FrameLayout wrapper = new FrameLayout(this);
        wrapper.setPadding(dp(22), dp(8), dp(22), 0);
        wrapper.addView(input, new FrameLayout.LayoutParams(-1, -2));
        AlertDialog dialog = new AlertDialog.Builder(this)
                .setTitle(isStart ? "输入起点" : "输入终点")
                .setMessage("可输入 01:21.031 或 81.031 秒")
                .setView(wrapper)
                .setNegativeButton("取消", null)
                .setPositiveButton("确定", null)
                .create();
        dialog.setOnShowListener(ignored -> dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(view -> {
            try {
                long value = parseTime(input.getText().toString());
                long minimum = Math.min(200, durationMs);
                long lower = isStart ? 0 : startMs + minimum;
                long upper = isStart ? endMs - minimum : durationMs;
                if (value < lower || value > upper) {
                    input.setError("请输入 " + formatTime(lower) + " 至 " + formatTime(upper) + " 内的时间");
                    return;
                }
                adjustBoundary(isStart, value, true);
                dialog.dismiss();
            } catch (IllegalArgumentException | ArithmeticException error) {
                input.setError("请检查时间格式，最多保留三位小数。");
            }
        }));
        dialog.show();
    }

    static long parseTime(String input) {
        String[] parts = input.trim().split(":", -1);
        if (parts.length > 3 || !parts[parts.length - 1].matches("[0-9]+(?:\\.[0-9]{1,3})?")) {
            throw new IllegalArgumentException("Invalid time");
        }
        long elapsed = 0;
        for (int index = 0; index + 1 < parts.length; index++) {
            if (!parts[index].matches("[0-9]+")) {
                throw new IllegalArgumentException("Invalid time component");
            }
            long component = Long.parseLong(parts[index]);
            if (index > 0 && component >= 60) {
                throw new IllegalArgumentException("Minutes out of range");
            }
            elapsed = Math.addExact(Math.multiplyExact(elapsed, 60), component);
        }
        BigDecimal seconds = new BigDecimal(parts[parts.length - 1]);
        if (parts.length > 1 && seconds.compareTo(BigDecimal.valueOf(60)) >= 0) {
            throw new IllegalArgumentException("Seconds out of range");
        }
        long prefix = Math.multiplyExact(elapsed, 60_000);
        return Math.addExact(prefix, seconds.movePointRight(3).longValueExact());
    }

    private void exportSelected() {
        if (source == null || loading || exporting || searching) {
            return;
        }
        player.pause();
        player.stop();
        playerHasMedia = false;
        lastSaved = null;
        MediaTaskService.export(this, source, startMs, endMs);
        requestTaskNotifications();
    }

    private void openSaved() {
        if (lastSaved == null) {
            return;
        }
        Intent intent = new Intent(Intent.ACTION_VIEW)
                .setDataAndType(lastSaved, "video/mp4")
                .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        try {
            startActivity(intent);
        } catch (ActivityNotFoundException failure) {
            setStatus("可以在相册的 SceneSeek 文件夹查看成片。", false);
        }
    }

    private void renderControls() {
        boolean hasSource = source != null;
        boolean busy = exporting || loading || searching;
        boolean editable = hasSource && !busy;
        pickButton.setEnabled(!busy);
        pickButton.setText(hasSource ? "更换视频" : "从相册选视频");
        editor.setVisibility(hasSource ? View.VISIBLE : View.GONE);
        playbackTime.setVisibility(hasSource ? View.VISIBLE : View.GONE);
        playerView.setVisibility(hasSource ? View.VISIBLE : View.INVISIBLE);
        emptyPreview.setVisibility(hasSource ? View.GONE : View.VISIBLE);
        searchCard.setVisibility(hasSource ? View.VISIBLE : View.GONE);
        searchProgress.setVisibility(searching ? View.VISIBLE : View.GONE);
        cancelSearchButton.setVisibility(searching ? View.VISIBLE : View.GONE);
        cancelExportButton.setVisibility(exporting ? View.VISIBLE : View.GONE);
        MediaTaskService.Job job = MediaTaskService.latest();
        boolean canCancel = job != null && !job.cancelled.get();
        cancelSearchButton.setEnabled(canCancel);
        cancelExportButton.setEnabled(canCancel);
        presetButton.setVisibility(activeHit == null && durationMs >= VLOG_END_MS ? View.VISIBLE : View.GONE);
        for (Button control : hitButtons) {
            control.setEnabled(editable);
        }
        for (View control : new View[] {presetButton, playButton, exportButton, startValue, endValue,
                startBar, endBar, nudges[0], nudges[1], nudges[2], nudges[3], queryField, searchButton}) {
            control.setEnabled(editable);
        }
        progressBar.setVisibility(exporting ? View.VISIBLE : View.GONE);
        openButton.setVisibility(lastSaved == null || exporting ? View.GONE : View.VISIBLE);
    }

    private void setStatus(String message, boolean error) {
        status.setText(message);
        status.setTextColor(error ? ERROR : MUTED);
        status.setVisibility(message.isEmpty() ? View.GONE : View.VISIBLE);
    }

    @Override
    protected void onStart() {
        super.onStart();
        foreground = true;
        main.post(playbackTick);
        MediaTaskService.observe(taskObserver);
    }

    @Override
    protected void onStop() {
        foreground = false;
        MediaTaskService.unobserve(taskObserver);
        player.pause();
        main.removeCallbacks(playbackTick);
        super.onStop();
    }

    @Override
    protected void onSaveInstanceState(Bundle saved) {
        saved.putInt("ignored_job", ignoredJobId);
        saved.putString("query", queryField.getText().toString());
        if (source != null) {
            saved.putString("source", source.toString());
            saved.putLong("start", startMs);
            saved.putLong("end", endMs);
        }
        if (lastSaved != null) {
            saved.putString("saved_clip", lastSaved.toString());
        }
        super.onSaveInstanceState(saved);
    }

    @Override
    protected void onDestroy() {
        main.removeCallbacksAndMessages(null);
        playerView.setPlayer(null);
        player.release();
        worker.shutdown();
        super.onDestroy();
    }

    private static long clamp(long value, long low, long high) {
        return Math.max(low, Math.min(high, value));
    }

    static String formatTime(long timeMs) {
        long hours = timeMs / 3_600_000;
        long minutes = timeMs / 60_000 % 60;
        long seconds = timeMs / 1000 % 60;
        long fraction = timeMs % 1000;
        if (hours != 0) {
            return String.format(Locale.ROOT, "%d:%02d:%02d.%03d", hours, minutes, seconds, fraction);
        }
        return String.format(Locale.ROOT, "%02d:%02d.%03d", minutes, seconds, fraction);
    }

    private int dp(float value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }

    private LinearLayout column() {
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        return layout;
    }

    private LinearLayout row() {
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.HORIZONTAL);
        layout.setGravity(Gravity.CENTER_VERTICAL);
        return layout;
    }

    private LinearLayout.LayoutParams spaced(int width, int height, int top) {
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(width, height);
        params.topMargin = dp(top);
        return params;
    }

    private TextView label(String content, float size, int color, boolean bold) {
        TextView text = new TextView(this);
        text.setText(content);
        text.setTextSize(size);
        text.setTextColor(color);
        if (bold) {
            text.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
        }
        return text;
    }

    private Button button(String content, int background, int color, int stroke) {
        Button button = new Button(this);
        button.setText(content);
        button.setAllCaps(false);
        button.setTextSize(14);
        button.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
        button.setTextColor(new ColorStateList(
                new int[][] {new int[] {-android.R.attr.state_enabled}, new int[0]},
                new int[] {0xFF62716C, color}));
        button.setMinWidth(0);
        button.setMinimumWidth(0);
        button.setMinHeight(0);
        button.setMinimumHeight(0);
        button.setPadding(dp(12), 0, dp(12), 0);
        button.setBackground(new RippleDrawable(ColorStateList.valueOf(0x33778281),
                shape(background, 11, stroke), null));
        button.setStateListAnimator(null);
        return button;
    }

    private GradientDrawable shape(int color, int radius, int stroke) {
        GradientDrawable drawable = new GradientDrawable();
        drawable.setColor(color);
        drawable.setCornerRadius(dp(radius));
        if (stroke != Color.TRANSPARENT) {
            drawable.setStroke(dp(1), stroke);
        }
        return drawable;
    }
}

package app.sceneseek;

import android.Manifest;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.pm.ServiceInfo;
import android.net.Uri;
import android.os.Build;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.PowerManager;
import android.os.SystemClock;
import android.util.Log;
import androidx.media3.common.util.UnstableApi;
import androidx.media3.transformer.Composition;
import androidx.media3.transformer.EditedMediaItem;
import androidx.media3.transformer.ExportException;
import androidx.media3.transformer.ExportResult;
import androidx.media3.transformer.ProgressHolder;
import androidx.media3.transformer.Transformer;
import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/** Owns user-initiated local media jobs while the UI is away. */
@UnstableApi
public final class MediaTaskService extends Service {
    private static final String TAG = "SceneSeekTasks";
    private static final String START = "app.sceneseek.START_MEDIA_TASK";
    private static final String CANCEL = "app.sceneseek.CANCEL_MEDIA_TASK";
    private static final String EXTRA_JOB = "media_job";
    private static final String CHANNEL = "local_media_jobs";
    private static final int NOTIFICATION_ID = 201;
    private static final ExecutorService WORKER = Executors.newSingleThreadExecutor();
    private static final OfflineSearch OFFLINE = new OfflineSearch();

    // Job state and observers are only accessed on the main thread.
    private static final List<Runnable> OBSERVERS = new ArrayList<>();
    private static Job latest;
    private static Job latestSearch;
    private static int nextJobId = 1;

    static final class Job {
        final int id = nextJobId++;
        final Uri source;
        final long firstMs;
        final long endMs;
        final String query;
        final AtomicBoolean cancelled = new AtomicBoolean();
        boolean finished;
        boolean error;
        int percent = -1;
        String message;
        List<OfflineSearch.Clip> clips;
        Uri saved;

        Job(Uri source, long firstMs, long endMs, String query) {
            this.source = source;
            this.firstMs = firstMs;
            this.endMs = endMs;
            this.query = query;
            message = isSearch() ? "正在准备本机搜索…" : "正在准备导出…";
        }

        boolean isSearch() {
            return query != null;
        }
    }

    private final Handler main = new Handler(Looper.getMainLooper());
    private final ProgressHolder progressHolder = new ProgressHolder();
    private NotificationManager notifications;
    private PowerManager.WakeLock wakeLock;
    private Job running;
    private int serviceStartId;
    private long mostRecentNoticeAt;
    private Transformer transformer;
    private File staging;

    private final Runnable exportTick = new Runnable() {
        @Override
        public void run() {
            if (transformer == null) {
                return;
            }
            if (transformer.getProgress(progressHolder) == Transformer.PROGRESS_STATE_AVAILABLE) {
                progress(running, "正在导出 " + progressHolder.progress + "%", progressHolder.progress);
            }
            main.postDelayed(this, 250);
        }
    };

    static Job latest() {
        return latest;
    }

    static Job latestSearch() {
        return latestSearch;
    }

    static void forgetVideo() {
        WORKER.execute(OFFLINE::forgetVideo);
    }

    static void observe(Runnable observer) {
        OBSERVERS.add(observer);
        observer.run();
    }

    static void unobserve(Runnable observer) {
        OBSERVERS.remove(observer);
    }

    private static void changed() {
        for (Runnable observer : new ArrayList<>(OBSERVERS)) {
            observer.run();
        }
    }

    static void search(Context context, Uri source, long duration, String query) {
        launch(context, new Job(source, 0, duration, query));
    }

    static void export(Context context, Uri source, long start, long end) {
        launch(context, new Job(source, start, end, null));
    }

    private static void launch(Context context, Job job) {
        if (latest != null && !latest.finished) {
            return;
        }
        latest = job;
        if (job.isSearch()) {
            latestSearch = job;
        }
        try {
            context.startForegroundService(command(context, START, job));
        } catch (RuntimeException error) {
            Log.w(TAG, "Cannot start media task", error);
            job.finished = true;
            job.error = true;
            job.message = "无法开始处理，请返回应用重试。";
        }
        changed();
    }

    static void cancel(Context context, Job job) {
        if (job != null && !job.finished) {
            context.startService(command(context, CANCEL, job));
        }
    }

    private static Intent command(Context context, String action, Job job) {
        return new Intent(context, MediaTaskService.class).setAction(action).putExtra(EXTRA_JOB, job.id);
    }

    @Override
    public void onCreate() {
        super.onCreate();
        notifications = getSystemService(NotificationManager.class);
        notifications.createNotificationChannel(new NotificationChannel(
                CHANNEL, "离线搜索和导出", NotificationManager.IMPORTANCE_LOW));
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        serviceStartId = startId;
        Job job = latest;
        if (intent == null || job == null || job.finished || intent.getIntExtra(EXTRA_JOB, -1) != job.id) {
            if (running == null) {
                stopSelfResult(startId);
            }
            return START_NOT_STICKY;
        }
        if (CANCEL.equals(intent.getAction()) && running == job) {
            cancelRunning(job);
        } else if (START.equals(intent.getAction()) && running == null) {
            running = job;
            try {
                startForeground(NOTIFICATION_ID, notification(job), ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC);
                mostRecentNoticeAt = SystemClock.elapsedRealtime();
                wakeLock = getSystemService(PowerManager.class)
                        .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "SceneSeek:LocalMedia");
                wakeLock.acquire(30 * 60 * 1_000L);
                if (job.isSearch()) {
                    WORKER.execute(() -> runSearch(job));
                } else {
                    startExport(job);
                }
            } catch (RuntimeException error) {
                Log.e(TAG, "Could not start foreground processing", error);
                if (running == job) {
                    finish(job, "无法开始处理，请重试。", true);
                }
            }
        }
        return START_NOT_STICKY;
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    private Notification notification(Job job) {
        Intent show = new Intent(this, MainActivity.class)
                .addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP | Intent.FLAG_ACTIVITY_SINGLE_TOP);
        PendingIntent open = PendingIntent.getActivity(this, 0, show,
                PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
        Notification.Builder builder = new Notification.Builder(this, CHANNEL)
                .setSmallIcon(android.R.drawable.ic_menu_slideshow)
                .setContentTitle(job.isSearch() ? "SceneSeek 离线搜索" : "SceneSeek 导出视频")
                .setContentText(job.message)
                .setOnlyAlertOnce(true)
                .setContentIntent(open);
        if (!job.finished) {
            builder.setOngoing(true).setProgress(100, Math.max(0, job.percent), job.percent < 0);
            if (Build.VERSION.SDK_INT >= 31) {
                builder.setForegroundServiceBehavior(Notification.FOREGROUND_SERVICE_IMMEDIATE);
            }
            if (!job.cancelled.get()) {
                PendingIntent cancel = PendingIntent.getService(this, job.id, command(this, CANCEL, job),
                        PendingIntent.FLAG_IMMUTABLE);
                builder.addAction(new Notification.Action.Builder(null, "取消", cancel).build());
            }
        } else {
            builder.setAutoCancel(true);
        }
        return builder.build();
    }

    private void progress(Job job, String message, int percent) {
        if (running != job || job.cancelled.get()) {
            return;
        }
        boolean stageChanged = job.percent < 0 || percent < 0 || (job.isSearch() && percent == 82);
        job.message = message;
        job.percent = percent;
        long now = SystemClock.elapsedRealtime();
        if (stageChanged || now - mostRecentNoticeAt >= 750) {
            showNotification(job);
            mostRecentNoticeAt = now;
        }
        changed();
    }

    private void showNotification(Job job) {
        if (Build.VERSION.SDK_INT < 33
                || checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED) {
            notifications.notify(NOTIFICATION_ID, notification(job));
        }
    }

    private void runSearch(Job job) {
        try {
            List<OfflineSearch.Clip> clips = OFFLINE.find(getApplicationContext(), job.source, job.endMs,
                    job.query, job.cancelled,
                    (message, percent) -> main.post(() -> progress(job, message, percent)));
            main.post(() -> {
                if (running != job) {
                    return;
                }
                if (job.cancelled.get()) {
                    finish(job, "已取消搜索。", false);
                    return;
                }
                job.clips = clips;
                finish(job, clips.isEmpty() ? "没找到符合描述的片段。"
                        : "找到 " + clips.size() + " 段，点此查看。", false);
            });
        } catch (IOException | RuntimeException | LinkageError failure) {
            if (!job.cancelled.get()) {
                Log.e(TAG, "Offline search failed", failure);
            }
            failSearch(job, "本机搜索未完成。可以重试、换一条视频或手动剪辑。");
        } catch (OutOfMemoryError failure) {
            OFFLINE.close();
            failSearch(job, "手机可用内存不足。可以关闭后台应用后重试或手动剪辑。");
        }
    }

    private void failSearch(Job job, String failure) {
        main.post(() -> finish(job, job.cancelled.get() ? "已取消搜索。" : failure, !job.cancelled.get()));
    }

    private void startExport(Job job) {
        File output = new File(getCacheDir(), "cut-" + UUID.randomUUID() + ".mp4");
        staging = output;
        try {
            transformer = MediaClips.transformer(this, new Transformer.Listener() {
                @Override
                public void onCompleted(Composition composition, ExportResult result) {
                    transformer = null;
                    staging = null;
                    main.removeCallbacks(exportTick);
                    progress(job, "正在保存到相册…", -1);
                    WORKER.execute(() -> publish(job, output));
                }

                @Override
                public void onError(Composition composition, ExportResult result, ExportException error) {
                    Log.e(TAG, "Export failed", error);
                    failExport(job, output, "导出失败（" + error.getErrorCodeName() + "）。可以缩短区间后重试。");
                }
            });
            EditedMediaItem edited = new EditedMediaItem.Builder(
                    MediaClips.interval(job.source, job.firstMs, job.endMs)).build();
            transformer.start(edited, output.getAbsolutePath());
            main.post(exportTick);
        } catch (RuntimeException failure) {
            Log.e(TAG, "Could not start export", failure);
            failExport(job, output, "导出未能启动，请检查视频后重试。");
        }
    }

    private void publish(Job job, File output) {
        try {
            Uri saved = MediaClips.saveToGallery(getApplicationContext(), output, job.cancelled);
            main.post(() -> {
                job.saved = saved;
                finish(job, "已保存至相册的 SceneSeek 文件夹。", false);
            });
        } catch (IOException | RuntimeException error) {
            if (!job.cancelled.get()) {
                Log.e(TAG, "Could not save export", error);
            }
            main.post(() -> finish(job, job.cancelled.get() ? "已取消导出。"
                    : "保存失败，请检查手机存储空间后重试。", !job.cancelled.get()));
        } finally {
            deleteStaging(output);
        }
    }

    private void failExport(Job job, File output, String message) {
        transformer = null;
        staging = null;
        deleteStaging(output);
        finish(job, message, true);
    }

    private void cancelRunning(Job job) {
        job.cancelled.set(true);
        job.message = "正在取消…";
        showNotification(job);
        changed();
        if (transformer != null) {
            transformer.cancel();
            transformer = null;
            deleteStaging(staging);
            staging = null;
            finish(job, "已取消导出。", false);
        }
    }

    private void finish(Job job, String message, boolean error) {
        if (running != job) {
            return;
        }
        running = null;
        job.finished = true;
        job.message = message;
        job.error = error;
        main.removeCallbacks(exportTick);
        releaseWakeLock();
        stopForeground(STOP_FOREGROUND_REMOVE);
        if (!job.cancelled.get() || job.saved != null) {
            showNotification(job);
        }
        stopSelfResult(serviceStartId);
        changed();
    }

    @Override
    public void onDestroy() {
        main.removeCallbacks(exportTick);
        if (running != null) {
            if (transformer != null) {
                transformer.cancel();
                transformer = null;
            }
            deleteStaging(staging);
            staging = null;
            running.cancelled.set(true);
            running.finished = true;
            running.error = true;
            running.message = "处理已中断，可以重新开始。";
            running = null;
            changed();
        }
        releaseWakeLock();
        super.onDestroy();
    }

    private void releaseWakeLock() {
        if (wakeLock != null && wakeLock.isHeld()) {
            wakeLock.release();
        }
        wakeLock = null;
    }

    private static void deleteStaging(File file) {
        if (file != null && file.exists() && !file.delete()) {
            Log.w(TAG, "Could not remove temporary export");
        }
    }
}

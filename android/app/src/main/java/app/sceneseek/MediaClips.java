package app.sceneseek;

import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Context;
import android.net.Uri;
import android.os.Environment;
import android.provider.MediaStore;
import androidx.media3.common.Format;
import androidx.media3.common.MediaItem;
import androidx.media3.common.MimeTypes;
import androidx.media3.common.util.UnstableApi;
import androidx.media3.transformer.Codec;
import androidx.media3.transformer.DefaultEncoderFactory;
import androidx.media3.transformer.ExportException;
import androidx.media3.transformer.Transformer;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicBoolean;

@UnstableApi
final class MediaClips {
    private MediaClips() {}

    static MediaItem interval(Uri source, long startMs, long endMs) {
        return new MediaItem.Builder()
                .setUri(source)
                .setClippingConfiguration(new MediaItem.ClippingConfiguration.Builder()
                        .setStartPositionMs(startMs)
                        .setEndPositionMs(endMs)
                        .build())
                .build();
    }

    static Transformer transformer(Context context, Transformer.Listener listener) {
        DefaultEncoderFactory encoders = new DefaultEncoderFactory.Builder(context).build();
        // Encode both tracks so the output contains only samples from the selected interval.
        Codec.EncoderFactory exactCut = new Codec.EncoderFactory() {
            @Override
            public Codec createForVideoEncoding(Format format) throws ExportException {
                return encoders.createForVideoEncoding(format);
            }

            @Override
            public Codec createForAudioEncoding(Format format) throws ExportException {
                return encoders.createForAudioEncoding(format);
            }

            @Override
            public boolean videoNeedsEncoding() {
                return true;
            }

            @Override
            public boolean audioNeedsEncoding() {
                return true;
            }
        };
        return new Transformer.Builder(context)
                .setVideoMimeType(MimeTypes.VIDEO_H264)
                .setAudioMimeType(MimeTypes.AUDIO_AAC)
                .setEncoderFactory(exactCut)
                .addListener(listener)
                .build();
    }

    static Uri saveToGallery(Context context, File staged, AtomicBoolean cancelled) throws IOException {
        if (cancelled.get()) {
            throw new IOException("已取消导出");
        }
        String timestamp = new SimpleDateFormat("yyyyMMdd-HHmmss-SSS", Locale.ROOT).format(new Date());
        ContentResolver resolver = context.getContentResolver();
        ContentValues video = new ContentValues();
        video.put(MediaStore.Video.Media.DISPLAY_NAME, "SceneSeek-" + timestamp + ".mp4");
        video.put(MediaStore.Video.Media.MIME_TYPE, "video/mp4");
        video.put(MediaStore.Video.Media.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/SceneSeek");
        video.put(MediaStore.Video.Media.IS_PENDING, 1);
        Uri saved = resolver.insert(MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY), video);
        if (saved == null) {
            throw new IOException("无法创建成片文件");
        }
        try {
            try (InputStream input = Files.newInputStream(staged.toPath());
                    OutputStream output = resolver.openOutputStream(saved)) {
                if (output == null || staged.length() == 0) {
                    throw new IOException("成片没有写入相册");
                }
                byte[] buffer = new byte[128 * 1024];
                int length;
                while (!cancelled.get() && (length = input.read(buffer)) >= 0) {
                    output.write(buffer, 0, length);
                }
            }
            if (cancelled.get()) {
                throw new IOException("已取消导出");
            }
            ContentValues published = new ContentValues();
            published.put(MediaStore.Video.Media.IS_PENDING, 0);
            if (resolver.update(saved, published, null, null) != 1) {
                throw new IOException("无法在相册中显示成片");
            }
            return saved;
        } catch (IOException | RuntimeException failure) {
            try {
                resolver.delete(saved, null, null);
            } catch (RuntimeException cleanupFailure) {
                failure.addSuppressed(cleanupFailure);
            }
            throw failure;
        }
    }
}

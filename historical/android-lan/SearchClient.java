package app.sceneseek;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.net.Uri;
import android.util.Base64;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.Proxy;
import java.net.SocketTimeoutException;
import java.net.URI;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

final class SearchClient {
    static final class Clip {
        final String reason;
        final boolean needsReview;
        long startMs;
        long endMs;

        Clip(long startMs, long endMs, String reason, boolean needsReview) {
            this.startMs = startMs;
            this.endMs = endMs;
            this.reason = reason;
            this.needsReview = needsReview;
        }
    }

    interface Progress {
        void update(String message, int percent);
    }

    static final class Failure extends IOException {
        Failure(String message) {
            super(message);
        }
    }

    private final URL endpoint;
    private final String token;
    private HttpURLConnection active;
    private boolean cancelled;

    SearchClient(URL endpoint, String token) {
        this.endpoint = endpoint;
        this.token = token;
    }

    static URL lanEndpoint(String input) {
        try {
            String text = input.trim();
            URI uri = URI.create(text.contains("://") ? text : "http://" + text);
            if (!"http".equalsIgnoreCase(uri.getScheme()) || uri.getUserInfo() != null
                    || uri.getRawQuery() != null || uri.getRawFragment() != null
                    || !uri.getPath().matches("/?") || uri.getPort() == 0 || uri.getPort() > 65535) {
                throw new IllegalArgumentException();
            }
            String hostname = uri.getHost();
            if (hostname == null || !hostname.matches("(?:[0-9]{1,3}\\.){3}[0-9]{1,3}")) {
                throw new IllegalArgumentException();
            }
            String[] octets = hostname.split("\\.");
            int first = Integer.parseInt(octets[0]);
            int second = Integer.parseInt(octets[1]);
            for (String octet : octets) {
                int value = Integer.parseInt(octet);
                if (value > 255 || !octet.equals(Integer.toString(value))) {
                    throw new IllegalArgumentException();
                }
            }
            boolean privateIp = first == 10 || first == 127 || (first == 192 && second == 168)
                    || (first == 172 && second >= 16 && second <= 31);
            if (!privateIp) {
                throw new IllegalArgumentException();
            }
            return new URL("http", hostname, uri.getPort() == -1 ? 8766 : uri.getPort(), "");
        } catch (IllegalArgumentException | IOException error) {
            throw new IllegalArgumentException("请输入电脑的局域网地址，例如 192.168.1.10:8766。");
        }
    }

    synchronized void cancel() {
        cancelled = true;
        if (active != null) {
            active.disconnect();
        }
    }

    List<Clip> find(Context context, Uri source, String query, Progress progress) throws IOException, JSONException {
        try {
            progress.update("正在连接电脑…", -1);
            long maxBytes = maxUploadBytes();
            if (maxBytes <= 0) {
                throw new Failure("电脑返回了无效的上传限制。");
            }
            try (AssetFileDescriptor descriptor = context.getContentResolver().openAssetFileDescriptor(source, "r")) {
                if (descriptor == null) {
                    throw new Failure("无法读取所选视频，请重新选取。");
                }
                try (InputStream input = descriptor.createInputStream()) {
                    long size = descriptor.getLength();
                    if (size > 0) {
                        return upload(input, size, maxBytes, query, progress);
                    }
                    progress.update("正在准备所选视频…", -1);
                    File staged = File.createTempFile("search-", ".video", context.getCacheDir());
                    try {
                        try (OutputStream output = Files.newOutputStream(staged.toPath())) {
                            copyVideo(input, output, maxBytes, 0, progress);
                        }
                        try (InputStream prepared = Files.newInputStream(staged.toPath())) {
                            return upload(prepared, staged.length(), maxBytes, query, progress);
                        }
                    } finally {
                        if (!staged.delete()) {
                            staged.deleteOnExit();
                        }
                    }
                }
            }
        } catch (SocketTimeoutException timeout) {
            throw new Failure("等待电脑响应超时，请检查电脑服务和 Wi-Fi 连接后重试。");
        }
    }

    private long maxUploadBytes() throws IOException, JSONException {
        HttpURLConnection connection = open("/v1/status");
        try {
            return response(connection).getLong("max_upload_bytes");
        } finally {
            close(connection);
        }
    }

    private List<Clip> upload(InputStream input, long size, long maxBytes, String query, Progress progress)
            throws IOException, JSONException {
        if (size <= 0 || size > maxBytes) {
            throw new Failure(size <= 0 ? "所选视频没有可读取的内容。" : sizeLimit(maxBytes));
        }
        HttpURLConnection connection = open("/v1/search");
        try {
            connection.setRequestMethod("POST");
            connection.setReadTimeout(600_000);
            connection.setDoOutput(true);
            connection.setFixedLengthStreamingMode(size);
            connection.setRequestProperty("Content-Type", "application/octet-stream");
            connection.setRequestProperty("X-SceneSeek-Query",
                    Base64.encodeToString(query.getBytes(StandardCharsets.UTF_8), Base64.URL_SAFE | Base64.NO_WRAP));
            progress.update("正在发送所选视频 0%", 0);
            try (OutputStream output = connection.getOutputStream()) {
                copyVideo(input, output, size, size, progress);
            } catch (IOException error) {
                if (error instanceof Failure) {
                    throw error;
                }
                int code = connection.getResponseCode();
                if (code >= 400) {
                    response(connection);
                }
                throw error;
            }
            progress.update("电脑正在定位片段，可以稍等片刻…", -1);
            JSONObject result = response(connection);
            String status = result.getString("status");
            if (!"matches_found".equals(status) && !"no_match".equals(status) && !"needs_review".equals(status)) {
                throw new Failure(result.optString("message", "电脑未能返回检索结果。"));
            }
            JSONArray entries = result.getJSONArray("clips");
            List<Clip> clips = new ArrayList<>(entries.length());
            for (int index = 0; index < entries.length(); index++) {
                JSONObject entry = entries.getJSONObject(index);
                long start = entry.getLong("start_ms");
                long end = entry.getLong("end_ms");
                if (start < 0 || end <= start) {
                    throw new Failure("电脑返回了无效的片段时码。");
                }
                clips.add(new Clip(start, end, entry.getString("reason"), entry.getBoolean("needs_review")));
            }
            if (("no_match".equals(status) && !clips.isEmpty()) || (!"no_match".equals(status) && clips.isEmpty())) {
                throw new Failure("电脑返回的结果状态和片段数量不一致。");
            }
            clips.sort(Comparator.comparingLong(clip -> clip.startMs));
            return clips;
        } finally {
            close(connection);
        }
    }

    private void copyVideo(InputStream input, OutputStream output, long maximum, long size, Progress progress)
            throws IOException {
        byte[] buffer = new byte[256 * 1024];
        long sent = 0;
        int prior = 0;
        int length;
        while ((length = input.read(buffer)) != -1) {
            checkCancelled();
            sent += length;
            if (sent > maximum) {
                throw new Failure(size > 0 ? "视频文件大小在读取时发生变化，请重试。" : sizeLimit(maximum));
            }
            output.write(buffer, 0, length);
            if (size > 0) {
                int percent = (int) (100.0 * sent / size);
                if (percent != prior) {
                    prior = percent;
                    progress.update("正在发送所选视频 " + percent + "%", percent);
                }
            }
        }
        if (size > 0 && sent != size) {
            throw new Failure("视频文件未能完整读取，请重试。");
        }
    }

    private synchronized void checkCancelled() throws Failure {
        if (cancelled) {
            throw new Failure("已取消搜索。");
        }
    }

    private synchronized HttpURLConnection open(String route) throws IOException {
        checkCancelled();
        HttpURLConnection connection = (HttpURLConnection) new URL(endpoint, route).openConnection(Proxy.NO_PROXY);
        connection.setConnectTimeout(8_000);
        connection.setReadTimeout(8_000);
        connection.setInstanceFollowRedirects(false);
        connection.setRequestProperty("Authorization", "Bearer " + token);
        active = connection;
        return connection;
    }

    private synchronized void close(HttpURLConnection connection) {
        connection.disconnect();
        if (active == connection) {
            active = null;
        }
    }

    private static JSONObject response(HttpURLConnection connection) throws IOException, JSONException {
        int code = connection.getResponseCode();
        InputStream body = code >= 200 && code < 300 ? connection.getInputStream() : connection.getErrorStream();
        if (body == null) {
            throw new Failure("电脑服务响应失败（HTTP " + code + "）。");
        }
        try (body; ByteArrayOutputStream bytes = new ByteArrayOutputStream()) {
            byte[] buffer = new byte[8192];
            int length;
            while ((length = body.read(buffer)) != -1) {
                if (bytes.size() + length > 2 * 1024 * 1024) {
                    throw new Failure("返回结果过大，可以试试更短的视频。");
                }
                bytes.write(buffer, 0, length);
            }
            JSONObject result = new JSONObject(new String(bytes.toByteArray(), StandardCharsets.UTF_8));
            if (code < 200 || code >= 300) {
                throw new Failure(result.optString("message", "电脑服务响应失败（HTTP " + code + "）。"));
            }
            return result;
        }
    }

    private static String sizeLimit(long maxBytes) {
        return "视频超过电脑设置的 " + maxBytes / (1024 * 1024) + " MB 上传上限。";
    }
}

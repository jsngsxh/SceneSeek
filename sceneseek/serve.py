"""Accept one authenticated video search at a time on a local network."""

import argparse
import base64
import binascii
from hmac import compare_digest
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import av

from .search import AnalysisError, DEFAULT_MODEL, DEFAULT_PORT, find_clips


class SearchServer(ThreadingHTTPServer):
    def __init__(self, address, token, model, model_port, max_bytes):
        super().__init__(address, SearchRequest)
        self.authorization = "Bearer " + token
        self.model = model
        self.model_port = model_port
        self.max_bytes = max_bytes
        self.search_lock = Lock()

    def model_ready(self):
        connection = HTTPConnection("127.0.0.1", self.model_port, timeout=3)
        try:
            connection.request("GET", "/health")
            response = connection.getresponse()
            return response.status == 200 and json.loads(response.read()).get("status") == "ok"
        except (OSError, HTTPException, ValueError, AttributeError):
            return False
        finally:
            connection.close()


class SearchRequest(BaseHTTPRequestHandler):
    server: SearchServer

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def log_message(self, format, *args):
        # Avoid recording client addresses, searches, or details of submitted material.
        pass

    def send_json(self, code, data):
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.close_connection = True
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def authorized(self):
        supplied = self.headers.get("Authorization", "").encode("latin-1")
        if compare_digest(supplied, self.server.authorization.encode("ascii")):
            return True
        self.send_json(401, {"status": "unauthorized", "message": "配对码不正确。"})
        return False

    def model_available(self):
        if self.server.model_ready():
            return True
        self.send_json(503, {"status": "model_unavailable", "message": "电脑上的模型还在启动，稍后重试。"})
        return False

    def do_GET(self):
        if self.path != "/v1/status":
            self.send_json(404, {"status": "not_found"})
            return
        if not self.authorized() or not self.model_available():
            return
        self.send_json(200, {"status": "ready", "max_upload_bytes": self.server.max_bytes})

    def do_POST(self):
        if self.path != "/v1/search":
            self.send_json(404, {"status": "not_found"})
            return
        if not self.authorized():
            return
        if self.headers.get("Transfer-Encoding") or self.headers.get_content_type() != "application/octet-stream":
            self.send_json(400, {"status": "invalid_request", "message": "无法识别视频上传格式。"})
            return
        try:
            size = int(self.headers.get("Content-Length", ""))
            query = base64.b64decode(self.headers.get("X-SceneSeek-Query", ""), altchars=b"-_", validate=True)
            query = query.decode("utf-8").strip()
            if not 1 <= len(query) <= 300 or size <= 0:
                raise ValueError
        except (ValueError, binascii.Error):
            self.send_json(400, {"status": "invalid_request", "message": "请提供一条视频和一条有效的搜索描述。"})
            return
        if size > self.server.max_bytes:
            self.send_json(413, {"status": "too_large", "message": "视频超过这台电脑设置的上传大小上限。"})
            return
        if not self.server.search_lock.acquire(blocking=False):
            self.send_json(409, {"status": "busy", "message": "电脑正在分析另一条视频，请稍后重试。"})
            return
        try:
            if not self.model_available():
                return
            with TemporaryDirectory(prefix="sceneseek-") as temp:
                source = Path(temp) / "video"
                with source.open("wb") as output:
                    remaining = size
                    while remaining:
                        chunk = self.rfile.read(min(remaining, 256 * 1024))
                        if not chunk:
                            raise ConnectionError("Upload interrupted")
                        output.write(chunk)
                        remaining -= len(chunk)
                result = find_clips(source, query, model=self.server.model, port=self.server.model_port)
            public_keys = ("status", "video_duration_ms", "analysis_ms", "clips")
            self.send_json(200, {key: result[key] for key in public_keys})
        except (ConnectionError, TimeoutError):
            self.send_json(400, {"status": "upload_interrupted", "message": "视频传输中断，请重新搜索。"})
        except (AnalysisError, av.FFmpegError, OSError, ValueError):
            self.send_json(422, {"status": "analysis_failed", "message": "电脑未能分析这条视频，可以重试或手动剪辑。"})
        finally:
            self.server.search_lock.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--model-port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--max-mib", type=int, default=512)
    parser.add_argument("--token-file", type=Path, required=True)
    args = parser.parse_args()
    token = args.token_file.read_text(encoding="ascii").strip()
    if len(token) < 16 or not token.isalnum() or args.max_mib <= 0:
        parser.error("配对码至少需要 16 个英文字母或数字，上传上限必须为正数")
    with SearchServer((args.host, args.port), token, args.model, args.model_port, args.max_mib * 1024**2) as server:
        print(f"SceneSeek listening on http://{args.host}:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()

"""Tiny live server (standard library only): the viewer page, a Server-Sent Events stream of
snapshots, a backlog for late-joining browsers, and pause / speed / step controls."""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer.html")
LITE_DROP = ("img", "bev", "gt", "raw", "fused", "tracks")


class Control:
    def __init__(self, fps: float):
        self.paused = False
        self.fps = fps  # 0 = as fast as possible
        self.step_once = False
        self.stop = False
        self.lock = threading.Lock()

    def wait(self) -> None:
        """Block while paused (a `step` request lets exactly one frame through)."""
        while True:
            with self.lock:
                if self.stop or not self.paused or self.step_once:
                    self.step_once = False
                    return
            time.sleep(0.05)

    def state(self) -> dict:
        return {"paused": self.paused, "fps": self.fps}


class LiveServer:
    def __init__(self, host: str, port: int, control: Control, backlog: int = 600):
        self.control = control
        self.cond = threading.Condition()
        self.latest: str | None = None
        self.version = 0
        self.backlog: deque = deque(maxlen=backlog)
        self.info: dict = {}
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # quiet
                pass

            def _send(self, code: int, body: bytes, ctype: str):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                u = urlparse(self.path)
                if u.path in ("/", "/index.html"):
                    with open(HTML, "rb") as f:
                        return self._send(200, f.read(), "text/html; charset=utf-8")
                if u.path == "/backlog":
                    with server.cond:
                        body = json.dumps({"info": server.info, "control": server.control.state(),
                                           "history": list(server.backlog)}).encode()
                    return self._send(200, body, "application/json")
                if u.path == "/control":
                    q = parse_qs(u.query)
                    c = server.control
                    with c.lock:
                        cmd = (q.get("cmd") or [""])[0]
                        if cmd == "pause":
                            c.paused = True
                        elif cmd == "resume":
                            c.paused = False
                        elif cmd == "step":
                            c.step_once = True
                        if "fps" in q:
                            c.fps = max(0.0, float(q["fps"][0]))
                    return self._send(200, json.dumps(c.state()).encode(), "application/json")
                if u.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    seen = -1
                    try:
                        while True:
                            with server.cond:
                                server.cond.wait_for(lambda: server.version != seen, timeout=15)
                                msg, seen_now = server.latest, server.version
                            if msg is None or seen_now == seen:
                                self.wfile.write(b": keep-alive\n\n")
                            else:
                                self.wfile.write(b"data: " + msg.encode() + b"\n\n")
                                seen = seen_now
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        return
                return self._send(404, b"not found", "text/plain")

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()

    def publish(self, snap: dict) -> None:
        msg = json.dumps(snap, separators=(",", ":"))
        lite = {k: v for k, v in snap.items() if k not in LITE_DROP}
        with self.cond:
            self.latest = msg
            self.version += 1
            self.backlog.append(lite)
            self.cond.notify_all()

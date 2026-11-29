"""HTTP front-end shared by the mission and obstacle simulators.

The handler only knows the transport.  Everything domain specific is delegated
to the simulator object that owns the loop:

* ``sim.PAGE``            HTML page served at ``/``
* ``sim.api_get(path)``   optional extra GET endpoints -> ``(bytes, content_type)``
* ``sim.api_post(path, payload)`` -> ``(json_payload, status)``

Camera and keyboard endpoints are generic: both front-ends use the same camera
presets, and the manual driving keys simply do nothing when a simulator has no
manual mode.
"""
from __future__ import annotations

import json
import mimetypes
import pathlib
from http.server import BaseHTTPRequestHandler
from urllib.parse import urlparse

import numpy as np

from .config import WEB


class SimHTTPHandler(BaseHTTPRequestHandler):
    server_version = "Robocon2027Sim/1.1"

    def log_message(self, fmt, *args):
        return

    @property
    def state(self):
        return self.server.state

    @property
    def sim(self):
        return self.server.sim

    # ------------------------------------------------------------- responses
    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: pathlib.Path, content_type: str):
        try:
            body = path.read_bytes()
        except OSError:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _bytes(self, body: bytes, content_type: str, extra=()):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-cache")
        for key, value in extra:
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # ------------------------------------------------------------------- GET
    def do_GET(self):
        try:
            self._get()
        except (BrokenPipeError, ConnectionResetError):
            raise
        except Exception as exc:  # noqa: BLE001 - never leave an empty reply
            self.log_error("GET %s failed: %r", self.path, exc)
            try:
                self.send_error(500, f"{type(exc).__name__}: {exc}")
            except Exception:  # noqa: BLE001
                pass

    def _get(self):
        path = urlparse(self.path).path
        if path == "/":
            page = getattr(self.sim, "PAGE", "index.html")
            return self._file(WEB / page, "text/html; charset=utf-8")
        if path == "/static/style.css":
            return self._file(WEB / "style.css", "text/css; charset=utf-8")
        if path == "/api/config":
            return self._json(self.state.config)
        if path == "/api/state":
            with self.state.lock:
                data = self.state.telemetry
            return self._json(data)
        if path == "/scene.mjb":
            accept = self.headers.get("Accept-Encoding", "")
            gz = "gzip" in accept and bool(self.state.scene_gzip)
            body = self.state.scene_gzip if gz else self.state.scene_bytes
            if not body:
                self.send_error(503, "scene binary is still compiling")
                return
            extra = [("X-Scene-Version", str(self.state.scene_version))]
            if gz:
                extra += [("Content-Encoding", "gzip"), ("Vary", "Accept-Encoding")]
            return self._bytes(body, "application/octet-stream", extra)
        if path == "/api/pose":
            with self.state.pose_lock:
                body = self.state.pose_packet
            if not body:
                self.send_error(503, "waiting for first pose")
                return
            return self._bytes(body, "application/octet-stream", [("Cache-Control", "no-store")])
        if path == "/map.png":
            return self._bytes(self.state.map_png, "image/png")
        if path == "/api/perception.jpg":
            body = self.state.depth_jpeg
            if not body:
                self.send_error(503, "waiting for depth frame")
                return
            return self._bytes(body, "image/jpeg", [("Cache-Control", "no-cache, no-store, must-revalidate")])
        extra = self.sim.api_get(path) if hasattr(self.sim, "api_get") else None
        if extra is not None:
            return self._bytes(extra[0], extra[1])
        if path.startswith("/static/"):
            rel = path[len("/static/"):]
            if not rel or ".." in rel or rel.startswith("/"):
                self.send_error(404)
                return
            target = (WEB / rel).resolve()
            try:
                target.relative_to(WEB.resolve())
            except ValueError:
                self.send_error(404)
                return
            ext = target.suffix.lower()
            content_type = {
                ".js": "application/javascript; charset=utf-8",
                ".mjs": "application/javascript; charset=utf-8",
                ".css": "text/css; charset=utf-8",
                ".wasm": "application/wasm",
                ".map": "application/json; charset=utf-8",
                ".html": "text/html; charset=utf-8",
                ".json": "application/json; charset=utf-8",
            }.get(ext) or mimetypes.guess_type(str(target))[0] or "application/octet-stream"
            return self._file(target, content_type)
        self.send_error(404)

    # ------------------------------------------------------------------ POST
    def do_POST(self):
        path = urlparse(self.path).path
        try:
            length = min(int(self.headers.get("Content-Length", "0")), 65536)
            payload = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError):
            return self._json({"error": "invalid json"}, 400)
        if path == "/api/camera":
            self._camera(payload)
            return self._json({"ok": True})
        if path == "/api/keys":
            valid = {"w", "a", "s", "d", "q", "e", "space", "shift"}
            with self.state.lock:
                self.state.keys = {str(k).lower() for k in payload.get("keys", []) if str(k).lower() in valid}
            return self._json({"ok": True})
        result = self.sim.api_post(path, payload) if hasattr(self.sim, "api_post") else None
        if result is None:
            self.send_error(404)
            return
        body, code = result
        return self._json(body, code)

    def _camera(self, payload):
        mode = payload.get("mode")
        clip = lambda v, lo, hi: float(np.clip(v, lo, hi))  # noqa: E731
        with self.state.lock:
            if mode in ("chase", "top", "wide", "orbit"):
                self.state.camera_mode = mode
                if mode == "orbit":
                    self.state.orbit_azimuth = float(payload.get("azimuth", self.state.orbit_azimuth))
                    self.state.orbit_elevation = clip(payload.get("elevation", self.state.orbit_elevation), -88.0, 20.0)
                    self.state.orbit_distance = clip(payload.get("distance", self.state.orbit_distance), 1.8, 18.0)
            elif mode == "orbit_delta":
                self.state.camera_mode = "orbit"
                self.state.orbit_azimuth = (self.state.orbit_azimuth + float(payload.get("dazimuth", 0.0))) % 360.0
                self.state.orbit_elevation = clip(self.state.orbit_elevation + float(payload.get("delevation", 0.0)), -88.0, 20.0)
                self.state.orbit_distance = clip(self.state.orbit_distance + float(payload.get("ddistance", 0.0)), 1.8, 18.0)

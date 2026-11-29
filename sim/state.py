"""Shared mutable state between a simulator loop and its HTTP front-end."""
from __future__ import annotations

import threading


class SimState:
    """Everything the browser front-end may read while the loop is running.

    Both front-ends (logistics mission and obstacle course) share this object
    so the HTTP layer stays identical; fields a given simulator does not use
    simply stay empty.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.paused = False
        self.pose_lock = threading.Lock()
        self.pose_packet = b""
        self.pose_seq = 0
        self.pose_time = 0.0
        self.scene_bytes: bytes = b""
        self.scene_gzip: bytes = b""
        self.scene_version = 0
        self.reset_id = 0
        self.camera_mode = "chase"
        self.orbit_azimuth = 135.0
        self.orbit_elevation = -28.0
        self.orbit_distance = 6.0
        self.reset_requested = False
        # Mission-only authoring state (kept here so the shared server compiles).
        self.layout_requested: list[tuple[float, float]] | None = None
        self.layout_confirmed = False
        self.layout_applied = threading.Event()
        self.relocalize_requested = False
        self.pending_mode: str | None = None
        self.keys: set[str] = set()
        self.telemetry: dict = {"ok": False}
        self.map_png = b""
        self.depth_jpeg = b""
        self.config: dict = {}
        self.error: str | None = None

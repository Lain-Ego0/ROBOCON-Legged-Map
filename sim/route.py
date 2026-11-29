"""Reference trajectory for the obstacle course and its tracker.

The route is a manually authored polyline in field coordinates, stored as JSON.

    {
      "name": "obstacle-default",
      "cruise": 0.55,
      "points": [[x, y, speed], ...]       # speed optional, m/s
    }

Tracking is pure pursuit on the arc-length parameterised line with a
monotonic progress counter, so the robot cannot "jump back" to an earlier
segment after a slip, and the dashboard can report real progress.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class ReferenceRoute:
    points: np.ndarray                 # (N, 2)
    speeds: np.ndarray                 # (N,)
    name: str = "route"
    loop: bool = False
    arc: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def __post_init__(self):
        self.points = np.asarray(self.points, dtype=np.float64).reshape(-1, 2)
        self.speeds = np.asarray(self.speeds, dtype=np.float64).reshape(-1)
        if len(self.speeds) != len(self.points):
            raise ValueError("route needs one speed per point")
        if len(self.points) < 2:
            raise ValueError("route needs at least two points")
        seg = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self.arc = np.concatenate([[0.0], np.cumsum(seg)])

    # ------------------------------------------------------------- factories
    @classmethod
    def from_json(cls, path: str | Path) -> "ReferenceRoute":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        raw = data["points"]
        pts, speeds = [], []
        cruise = float(data.get("cruise", 0.55))
        for item in raw:
            if len(item) >= 3:
                pts.append((float(item[0]), float(item[1])))
                speeds.append(float(item[2]))
            else:
                pts.append((float(item[0]), float(item[1])))
                speeds.append(cruise)
        return cls(np.array(pts), np.array(speeds), name=data.get("name", Path(path).stem),
                   loop=bool(data.get("loop", False)))

    @classmethod
    def from_waypoints(cls, waypoints, cruise: float = 0.55, step: float = 0.12,
                       name: str = "route") -> "ReferenceRoute":
        pts = np.asarray([(float(p[0]), float(p[1])) for p in waypoints], dtype=np.float64)
        dense = [pts[0]]
        for a, b in zip(pts, pts[1:]):
            dist = float(np.linalg.norm(b - a))
            n = max(1, int(math.ceil(dist / step)))
            for k in range(1, n + 1):
                dense.append(a + (b - a) * (k / n))
        dense = np.asarray(dense, dtype=np.float64)
        return cls(dense, np.full(len(dense), cruise), name=name)

    # ----------------------------------------------------------------- query
    @property
    def length(self) -> float:
        return float(self.arc[-1])

    def point_at(self, s: float) -> np.ndarray:
        s = max(0.0, min(self.length, float(s)))
        k = int(np.searchsorted(self.arc, s, side="right") - 1)
        k = max(0, min(len(self.points) - 2, k))
        span = max(1e-9, self.arc[k + 1] - self.arc[k])
        t = (s - self.arc[k]) / span
        return self.points[k] * (1.0 - t) + self.points[k + 1] * t

    def speed_at(self, s: float) -> float:
        s = max(0.0, min(self.length, float(s)))
        k = int(np.searchsorted(self.arc, s, side="right") - 1)
        k = max(0, min(len(self.speeds) - 1, k))
        return float(self.speeds[k])

    def tangent_at(self, s: float) -> np.ndarray:
        a = self.point_at(s - 0.05)
        b = self.point_at(s + 0.05)
        d = b - a
        n = float(np.linalg.norm(d))
        return d / n if n > 1e-9 else np.array([1.0, 0.0])

    def to_dict(self) -> dict:
        return {"name": self.name, "loop": self.loop, "cruise": float(np.median(self.speeds)),
                "length": round(self.length, 2),
                "points": [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(v), 3)]
                           for p, v in zip(self.points, self.speeds)]}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")


class RouteTracker:
    """Pure-pursuit tracker on a ReferenceRoute with monotonic progress."""

    def __init__(self, route: ReferenceRoute, lookahead: float = 0.62):
        self.route = route
        self.lookahead = float(lookahead)
        self.s = 0.0
        self.done = False
        self.cross_track = 0.0
        self.heading_error = 0.0

    def reset(self, s: float = 0.0):
        self.s = float(s)
        self.done = False
        self.cross_track = 0.0
        self.heading_error = 0.0

    def _project(self, xy: np.ndarray) -> tuple[float, float]:
        """Arc length of the closest point and the signed cross-track error."""
        lo = max(0.0, self.s - 0.6)
        hi = min(self.route.length, self.s + 2.2)
        idx = np.where((self.route.arc >= lo) & (self.route.arc <= hi))[0]
        if len(idx) < 2:
            idx = np.arange(len(self.route.points))
        pts = self.route.points[idx]
        d = np.linalg.norm(pts - xy[None, :], axis=1)
        k = int(np.argmin(d))
        j = int(idx[k])
        j0 = max(0, j - 1)
        j1 = min(len(self.route.points) - 1, j + 1)
        a, b = self.route.points[j0], self.route.points[j1]
        seg = b - a
        seg_len = float(np.linalg.norm(seg))
        if seg_len < 1e-9:
            return float(self.route.arc[j]), 0.0
        t = float(np.clip(np.dot(xy - a, seg) / (seg_len * seg_len), 0.0, 1.0))
        proj = a + seg * t
        s = float(self.route.arc[j0] + seg_len * t)
        # left of the direction of travel is positive
        cross = float((seg[0] * (xy[1] - a[1]) - seg[1] * (xy[0] - a[0])) / seg_len)
        return s, cross

    def command(self, pose: np.ndarray, speed_scale: float = 1.0, max_speed: float = 0.9):
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        xy = np.array([x, y])
        s_now, cross = self._project(xy)
        if s_now > self.s - 0.15:            # ignore backward projections from slips
            self.s = max(self.s, s_now)
        remain = self.route.length - self.s
        look = min(self.route.length, self.s + self.lookahead)
        target = self.route.point_at(look)
        d = target - xy
        dist = float(np.linalg.norm(d))
        err = (math.atan2(d[1], d[0]) - yaw + math.pi) % (2 * math.pi) - math.pi
        speed = min(max_speed, self.route.speed_at(look)) * max(0.1, float(speed_scale))
        speed *= max(0.25, 1.0 - abs(err) / 1.5)
        if remain < 0.7:
            speed *= max(0.25, remain / 0.7)
        wz = float(np.clip(1.9 * err, -1.2, 1.2))
        vy = float(np.clip(-0.8 * cross, -0.28, 0.28))
        self.cross_track = cross
        self.heading_error = err
        if remain < 0.30 and dist < 0.55:
            self.done = True
            speed = 0.0
            vy = 0.0
            wz = 0.0
        cmd = np.array([speed, vy, wz], dtype=np.float32)
        info = {
            "progress": round(self.s, 3),
            "remain": round(remain, 3),
            "cross_track": round(cross, 3),
            "heading_error": round(math.degrees(err), 2),
            "lookahead": [round(float(target[0]), 3), round(float(target[1]), 3)],
            "dist_to_target": round(dist, 3),
            "done": self.done,
        }
        return cmd, info

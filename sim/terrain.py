"""2.5-D elevation map for the obstacle course.

The map is built from the spinning LiDAR and the body-mounted depth camera.
Both sensors return metric points; the map keeps, for every world cell, the
highest surface seen so far (a step top is what a foot must clear), plus a hit
counter so unknown cells stay distinguishable from "flat ground at z=0".

Everything is expressed in the field/world frame used by the localizer, so the
same map can drive the reference tracker, the speed guard and the dashboard.
"""
from __future__ import annotations

import math

import numpy as np

FIELD_BOUNDS = (-7.2, 7.6, -3.2, 3.2)    # x0, x1, y0, y1 (obstacle half of the field)
ROBOT_FOOTPRINT = 0.30                    # drop self-returns inside this radius
MAX_HEIGHT = 1.6
MIN_HEIGHT = -0.05


class ElevationMap:
    """World-frame max-height grid with a hit counter."""

    def __init__(self, resolution: float = 0.06, bounds=FIELD_BOUNDS):
        self.res = float(resolution)
        self.x0, self.x1, self.y0, self.y1 = bounds
        self.nx = int(round((self.x1 - self.x0) / self.res)) + 1
        self.ny = int(round((self.y1 - self.y0) / self.res)) + 1
        self.height = np.full((self.nx, self.ny), np.nan, dtype=np.float32)
        self.hits = np.zeros((self.nx, self.ny), dtype=np.uint16)

    # ------------------------------------------------------------------ build
    def reset(self):
        self.height.fill(np.nan)
        self.hits[:] = 0

    def _cells(self, points: np.ndarray):
        i = np.round((points[:, 0] - self.x0) / self.res).astype(np.int64)
        j = np.round((points[:, 1] - self.y0) / self.res).astype(np.int64)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        return i[ok], j[ok], points[ok]

    def integrate(self, points: np.ndarray, base_xy: np.ndarray | None = None,
                  min_range: float = 0.0) -> int:
        """Fuse world-frame points; returns the number of cells touched."""
        if points is None or len(points) == 0:
            return 0
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        z = points[:, 2]
        keep = (z > MIN_HEIGHT) & (z < MAX_HEIGHT) & np.isfinite(points).all(axis=1)
        if min_range > 0.0 and base_xy is not None:
            d = np.linalg.norm(points[:, :2] - np.asarray(base_xy, dtype=np.float64), axis=1)
            keep &= d > min_range
        points = points[keep]
        if len(points) == 0:
            return 0
        i, j, pts = self._cells(points)
        if len(i) == 0:
            return 0
        flat = self.height[i, j]
        z = pts[:, 2].astype(np.float32)
        merged = np.where(np.isnan(flat), z, np.maximum(flat, z))
        self.height[i, j] = merged
        np.add.at(self.hits, (i, j), 1)
        return int(np.unique(np.stack((i, j), axis=1), axis=0).shape[0])

    # ----------------------------------------------------------------- query
    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        i = int(round((x - self.x0) / self.res))
        j = int(round((y - self.y0) / self.res))
        return i, j

    def height_at(self, x: float, y: float, unknown: float = 0.0) -> float:
        i, j = self.cell_of(x, y)
        if not (0 <= i < self.nx and 0 <= j < self.ny):
            return unknown
        h = float(self.height[i, j])
        return unknown if not math.isfinite(h) else h

    def known(self, x: float, y: float) -> bool:
        i, j = self.cell_of(x, y)
        if not (0 <= i < self.nx and 0 <= j < self.ny):
            return False
        return bool(self.hits[i, j]) and math.isfinite(float(self.height[i, j]))

    def profile(self, start, end, step: float = 0.05):
        """Sample the surface along a segment: (distances, heights, known mask)."""
        a = np.asarray(start, dtype=np.float64)
        b = np.asarray(end, dtype=np.float64)
        length = float(np.linalg.norm(b - a))
        n = max(2, int(length / step) + 1)
        t = np.linspace(0.0, 1.0, n)
        xs = a[0] + (b[0] - a[0]) * t
        ys = a[1] + (b[1] - a[1]) * t
        i = np.clip(np.round((xs - self.x0) / self.res).astype(int), 0, self.nx - 1)
        j = np.clip(np.round((ys - self.y0) / self.res).astype(int), 0, self.ny - 1)
        h = self.height[i, j]
        known = np.isfinite(h) & (self.hits[i, j] > 0)
        return t * length, np.nan_to_num(h, nan=0.0), known

    def step_report(self, start, end, base_height: float) -> dict:
        """Slope-aware traversability over a segment.

        ``rise`` alone cannot tell a ramp from a wall: a 20 deg ramp climbs
        0.36 m over 1 m and used to be "blocked" exactly like a 0.36 m wall.
        The discriminator is the local gradient: a ramp changes height by a
        couple of centimetres per sample, a wall by tens of centimetres in one
        cell.  Heights are median-filtered first so a single stray point cannot
        stop the robot.
        """
        distances, heights, known = self.profile(start, end)
        if not np.any(known) or len(distances) < 3:
            return {"rise": 0.0, "drop": 0.0, "gradient": 0.0, "known": 0.0,
                    "blocked": False}
        h = heights.copy()
        for k in range(1, len(h) - 1):
            if known[k - 1] and known[k] and known[k + 1]:
                h[k] = float(np.median(h[k - 1:k + 2]))
        span = float(distances[1] - distances[0]) if len(distances) > 1 else 0.05
        span = max(span, 1e-6)
        pair_known = known[1:] & known[:-1]
        gradient = float(np.max(np.abs(np.diff(h))[pair_known]) / span) if np.any(pair_known) else 0.0
        hk = h[known]
        rise = float(np.max(hk) - base_height)
        drop = float(base_height - np.min(hk))
        coverage = float(known.mean())
        # A ~0.25 m step is still climbable by the rough policy; only a
        # steeper-than-45deg face above that refuses the route.
        blocked = bool(gradient > 1.0 and rise > 0.35)
        return {"rise": rise, "drop": drop, "gradient": gradient,
                "known": coverage, "blocked": blocked}

    def slope_at(self, x: float, y: float, r: float = 0.12) -> float:
        h = self.height_at(x, y)
        gx = (self.height_at(x + r, y) - self.height_at(x - r, y)) / (2 * r)
        gy = (self.height_at(x, y + r) - self.height_at(x, y - r)) / (2 * r)
        return float(math.hypot(gx, gy))

    # ------------------------------------------------------------- telemetry
    def downsampled(self, nx: int = 180, ny: int = 54):
        """Coarse height grid for the dashboard (meters, -1 for unknown)."""
        fi = np.linspace(0, self.nx - 1, nx).astype(int)
        fj = np.linspace(0, self.ny - 1, ny).astype(int)
        sub = self.height[np.ix_(fi, fj)]
        sub = np.where(np.isfinite(sub), sub, -1.0)
        return np.round(sub, 3).tolist()


class DepthCloud:
    """Sparse world-frame point cloud from the body-mounted depth camera.

    Reuses the same mount/FOV as the mission perception camera, but keeps raw
    points instead of fitting box tops: the obstacle elevation map wants the
    whole near field, including the floor and obstacle faces.
    """

    def __init__(self, model, data, width: int = 64, height: int = 36, max_range: float = 3.0):
        import mujoco

        from .perception import CAMERA_FOV_X, CAMERA_FOV_Y, CAMERA_HEIGHT, CAMERA_OFFSET, CAMERA_PITCH, CAMERA_WIDTH, _camera_basis
        import math

        self.mujoco = mujoco
        self.model = model
        self.data = data
        self.base_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.offset = CAMERA_OFFSET
        self.max_range = float(max_range)
        self.width = width
        self.height = height
        # Keep the mission camera's field of view and pitch so both pages see
        # the same near field.
        dirs = []
        for v in range(height):
            ty = math.tan(CAMERA_FOV_Y * 0.5) * (1.0 - 2.0 * v / (height - 1))
            for u in range(width):
                tx = math.tan(CAMERA_FOV_X * 0.5) * (2.0 * u / (width - 1) - 1.0)
                d = np.array([1.0, tx, ty], dtype=np.float64)
                dirs.append(d / np.linalg.norm(d))
        self.directions = np.asarray(dirs, dtype=np.float64)
        self._geomid = np.full(len(self.directions), -1, dtype=np.int32)
        self._dist = np.full(len(self.directions), -1.0, dtype=np.float64)
        self._basis = _camera_basis
        self.camera_pitch = CAMERA_PITCH
        self.source_fov = (CAMERA_WIDTH, CAMERA_HEIGHT)
        self.robot_mask = np.zeros(model.nbody, dtype=bool)
        for body_id in range(model.nbody):
            parent = body_id
            while parent > 0 and parent != self.base_body:
                parent = int(model.body_parentid[parent])
            if parent == self.base_body:
                self.robot_mask[body_id] = True

    def scan(self, base_pos: np.ndarray, base_quat: np.ndarray) -> np.ndarray:
        fwd, right, up = self._basis(base_quat)
        from .perception import _quat_rotate
        origin = np.asarray(base_pos, dtype=np.float64) + _quat_rotate(base_quat, self.offset)
        dirs = (self.directions[:, 0:1] * fwd[None, :]
                + self.directions[:, 1:2] * right[None, :]
                + self.directions[:, 2:3] * up[None, :])
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        self._geomid.fill(-1)
        self._dist.fill(-1.0)
        self.mujoco.mj_multiRay(
            self.model, self.data, origin, dirs.ravel(), None, True, int(self.base_body),
            self._geomid, self._dist, None, len(dirs), self.max_range)
        valid = (self._dist > 0.05) & (self._dist < self.max_range)
        if np.any(valid):
            # bodyexclude does not cover the robot's descendants; drop any
            # point that landed on the robot itself.
            bodies = self.model.geom_bodyid[self._geomid[valid]]
            keep = ~self.robot_mask[bodies]
            if not np.all(keep):
                idx = np.flatnonzero(valid)[~keep]
                valid[idx] = False
        if not np.any(valid):
            return np.zeros((0, 3))
        return origin + dirs[valid] * self._dist[valid][:, None]

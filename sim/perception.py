"""Depth/segmentation camera perception for the cargo boxes.

The simulator does not hand the controller ``data.xpos[block]`` for control.
This module models a forward-looking depth camera on the robot: it casts a
fixed grid of rays from a body-mounted camera, keeps the hits on cargo geoms,
and fits each box top from the returned 3-D points.  The mission consumes the
resulting box centres, not the simulator body pose.

A real implementation would replace the ray caster with an RGB-D camera or a
depth + instance-segmentation model.  The rest of the interface (category +
metric box centre + freshness) stays the same.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import CATEGORY_RGBA, CATEGORY_ZH

# Camera mount in base_link coordinates.  It sits above the arm cups so a
# stowed arm does not cover the box top during the final approach.
CAMERA_OFFSET = (0.10, 0.0, 0.38)
CAMERA_PITCH = math.radians(35.0)
CAMERA_FOV_X = math.radians(110.0)
CAMERA_FOV_Y = math.radians(95.0)
CAMERA_WIDTH = 128
CAMERA_HEIGHT = 96
CAMERA_RANGE = 3.6
PERCEPTION_HZ = 10.0
BOX_SIZE = 0.20
BOX_HALF = BOX_SIZE * 0.5
COLOR_TOLERANCE = 0.35


def _quat_rotate(q, v):
    qw, qx, qy, qz = q
    xyz = np.array([qx, qy, qz], dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    return v + 2.0 * qw * np.cross(xyz, v) + 2.0 * np.cross(xyz, np.cross(xyz, v))


def _camera_basis(base_quat):
    pitch = CAMERA_PITCH
    fwd_local = np.array([math.cos(pitch), 0.0, -math.sin(pitch)])
    right_local = np.array([0.0, 1.0, 0.0])
    up_local = np.cross(fwd_local, right_local)
    return (
        _quat_rotate(base_quat, fwd_local),
        _quat_rotate(base_quat, right_local),
        _quat_rotate(base_quat, up_local),
    )


def _category_from_color(rgba) -> str | None:
    rgb = np.asarray(rgba[:3], dtype=np.float64)
    best = None
    for category, color in CATEGORY_RGBA.items():
        ref = np.asarray(color[:3], dtype=np.float64)
        distance = float(np.linalg.norm(rgb - ref))
        if best is None or distance < best[0]:
            best = (distance, category)
    if best is None or best[0] > COLOR_TOLERANCE:
        return None
    return best[1]


@dataclass
class BoxDetection:
    category: str
    position: np.ndarray
    confidence: float
    points: int

    def __post_init__(self):
        self.category_zh = CATEGORY_ZH.get(self.category, self.category)


class DepthBoxDetector:
    """Ray-cast depth camera that reports axis-aligned box-top centres."""

    def __init__(self, model, data):
        import mujoco

        self.mujoco = mujoco
        self.model = model
        self.data = data
        self.base_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self._block_geoms = {
            gid for gid in range(model.ngeom)
            if (model.geom(gid).name or "").startswith("block_")
        }
        # Precompute the camera ray grid in camera coordinates.
        self._directions = []
        for v in range(CAMERA_HEIGHT):
            ty = math.tan(CAMERA_FOV_Y * 0.5) * (1.0 - 2.0 * v / (CAMERA_HEIGHT - 1))
            for u in range(CAMERA_WIDTH):
                tx = math.tan(CAMERA_FOV_X * 0.5) * (2.0 * u / (CAMERA_WIDTH - 1) - 1.0)
                direction = np.array([1.0, tx, ty], dtype=np.float64)
                direction /= np.linalg.norm(direction)
                self._directions.append(direction)
        self._directions = np.asarray(self._directions, dtype=np.float64)
        self._geomid = np.full(len(self._directions), -1, dtype=np.int32)
        self._dist = np.full(len(self._directions), -1.0, dtype=np.float64)
        self.last_scan_points = 0

    def scan(self, base_pos: np.ndarray, base_quat: np.ndarray) -> list[BoxDetection]:
        if not self._block_geoms:
            return []
        fwd, right, up = _camera_basis(base_quat)
        origin = np.asarray(base_pos, dtype=np.float64) + _quat_rotate(base_quat, CAMERA_OFFSET)
        # Rotate the precomputed camera-frame grid into the body/world frame.
        # Camera forward is local +x in the basis, right +y, up +z.
        dirs = (
            self._directions[:, 0:1] * fwd[None, :]
            + self._directions[:, 1:2] * right[None, :]
            + self._directions[:, 2:3] * up[None, :]
        )
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        self._geomid.fill(-1)
        self._dist.fill(-1.0)
        self.mujoco.mj_multiRay(
            self.model, self.data, origin, dirs.ravel(),
            None, True, int(self.base_body), self._geomid, self._dist, None,
            len(dirs), CAMERA_RANGE,
        )
        points: dict[int, list[np.ndarray]] = {}
        for gid, distance, direction in zip(self._geomid, self._dist, dirs):
            if gid < 0 or distance < 0.0 or int(gid) not in self._block_geoms:
                continue
            points.setdefault(int(gid), []).append(origin + direction * distance)
        detections: list[BoxDetection] = []
        for gid, cloud in points.items():
            cloud = np.asarray(cloud, dtype=np.float64)
            if len(cloud) < 3:
                continue
            category = _category_from_color(self.model.geom_rgba[gid])
            if category is None:
                continue
            top = float(cloud[:, 2].max())
            top_points = cloud[cloud[:, 2] > top - 0.025]
            if len(top_points) < 3:
                top_points = cloud
            lo = top_points[:, :2].min(axis=0)
            hi = top_points[:, :2].max(axis=0)
            span = hi - lo
            # A full top is 0.20 m.  Partial views still estimate the centre,
            # but get a lower confidence and are refined on the next scan.
            confidence = min(1.0, len(top_points) / 40.0) * min(
                1.0, (float(span[0]) * float(span[1])) / (BOX_SIZE * BOX_SIZE)
            )
            centre = np.array([
                (lo[0] + hi[0]) * 0.5,
                (lo[1] + hi[1]) * 0.5,
                top - BOX_HALF,
            ], dtype=np.float64)
            detections.append(BoxDetection(category, centre, confidence, len(cloud)))
        self.last_scan_points = int(sum(len(v) for v in points.values()))
        return detections


class PerceptionWorld:
    """Associate detections with cargo identities and expose box positions."""

    def __init__(self, model, data, cargo, detector: DepthBoxDetector | None = None):
        self.cargo = cargo
        self.detector = detector or DepthBoxDetector(model, data)
        self.positions: dict[int, np.ndarray] = {}
        self.last_seen: dict[int, float] = {}
        self.last_scan_time = -1.0
        self.detections: list[BoxDetection] = []
        self.reset()

    def reset(self) -> None:
        self.positions = {
            c.index: np.asarray(c.initial, dtype=np.float64).copy()
            for c in self.cargo.cargo
        }
        self.last_seen = {c.index: -1.0 for c in self.cargo.cargo}
        self.last_scan_time = -1.0
        self.detections = []

    def update(self, base_pos, base_quat, now: float) -> list[BoxDetection]:
        detections = self.detector.scan(base_pos, base_quat)
        self.detections = detections
        self.last_scan_time = float(now)
        # Greedy one-to-one association by category and distance to the last
        # known position.  This is the equivalent of tracking detections over
        # time; it does not read the simulator's body pose.
        candidates = []
        for det in detections:
            for c in self.cargo.cargo:
                if c.side != 0 or c.category != det.category:
                    continue
                prior = self.positions.get(c.index, np.asarray(c.initial, dtype=np.float64))
                distance = float(np.linalg.norm(det.position - prior))
                # A known storage layout is a reliable prior; only a nearly
                # complete top view should replace it.  Partial views with the
                # arm or another box in front can shift the fitted centre by
                # tens of centimetres, which would send the base to the wrong
                # approach point.  High-confidence close-range views refine the
                # pose; delivered boxes are allowed to move far from storage.
                if c.deposited_zone:
                    if det.confidence < 0.30:
                        continue
                    max_distance = 1.6
                else:
                    if det.confidence < 0.50:
                        continue
                    max_distance = 0.60 if det.confidence >= 0.80 else 0.35
                if distance > max_distance:
                    continue
                candidates.append((distance, c.index, det))
        candidates.sort(key=lambda item: item[0])
        used_cargo: set[int] = set()
        used_det: set[int] = set()
        for distance, index, det in candidates:
            if index in used_cargo or id(det) in used_det:
                continue
            used_cargo.add(index)
            used_det.add(id(det))
            self.positions[index] = det.position.copy()
            self.last_seen[index] = float(now)
        return detections

    def set_position(self, c, position) -> None:
        """Seed a known pose (for example the command used to release a box)."""
        self.positions[c.index] = np.asarray(position, dtype=np.float64).copy()

    def position(self, c) -> np.ndarray:
        return self.positions.get(c.index, np.asarray(c.initial, dtype=np.float64)).copy()

    def fresh(self, c, now: float, max_age: float = 2.0) -> bool:
        return self.last_seen.get(c.index, -1.0) >= 0.0 and (now - self.last_seen[c.index]) <= max_age

    def snapshot(self) -> list[dict]:
        return [
            {
                "category": det.category,
                "position": [round(float(v), 3) for v in det.position],
                "confidence": round(float(det.confidence), 3),
                "points": det.points,
            }
            for det in self.detections
        ]

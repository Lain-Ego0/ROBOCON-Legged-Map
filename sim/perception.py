"""Depth/segmentation camera perception for the cargo boxes.

The simulator does not hand the controller ``data.xpos[block]`` for control.
This module models an Intel RealSense D435i-style depth camera on the robot:
it casts a fixed grid of rays from a body-mounted camera, keeps the hits on
cargo geoms, and fits each box top from the returned 3-D points.  The mission consumes the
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
CAMERA_OFFSET = (0.06, 0.0, 0.26)
CAMERA_PITCH = math.radians(25.0)
CAMERA_FOV_X = math.radians(87.0)
CAMERA_FOV_Y = math.radians(58.0)
CAMERA_WIDTH = 160
CAMERA_HEIGHT = 90
CAMERA_RANGE = 3.0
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
    # Camera-right in the base frame is -y (the robot's right side).  Using
    # +y here produced a horizontally mirrored image and mirrored overlay.
    right_local = np.array([0.0, -1.0, 0.0])
    up_local = np.cross(right_local, fwd_local)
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
    pixel: tuple[int, int] = (0, 0)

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
        self.last_rgb = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
        self.last_depth = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH), dtype=np.float64)
        self._sky = np.array([7, 10, 16], dtype=np.float64)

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
        points: dict[int, list[tuple[np.ndarray, int, int]]] = {}
        rgb = np.tile(self._sky, (CAMERA_HEIGHT, CAMERA_WIDTH, 1))
        depth = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH), dtype=np.float64)
        for index, (gid, distance, direction) in enumerate(zip(self._geomid, self._dist, dirs)):
            if gid < 0 or distance < 0.0:
                continue
            v, u = divmod(index, CAMERA_WIDTH)
            depth[v, u] = distance
            rgba = np.asarray(self.model.geom_rgba[int(gid)], dtype=np.float64)
            base = rgba[:3] if rgba[3] > 0.02 else np.array([0.42, 0.44, 0.46])
            shade = max(0.32, 1.0 - 0.22 * distance)
            rgb[v, u] = np.clip(base * 255.0 * shade, 0, 255)
            if int(gid) in self._block_geoms:
                points.setdefault(int(gid), []).append(
                    (origin + direction * distance, u, v)
                )
        self.last_rgb = rgb.astype(np.uint8)
        self.last_depth = depth
        detections: list[BoxDetection] = []
        for gid, hits in points.items():
            cloud = np.asarray([hit[0] for hit in hits], dtype=np.float64)
            if len(cloud) < 3:
                continue
            category = _category_from_color(self.model.geom_rgba[gid])
            if category is None:
                continue
            top = float(cloud[:, 2].max())
            top_idx = np.where(cloud[:, 2] > top - 0.025)[0]
            if len(top_idx) < 3:
                top_idx = np.arange(len(cloud))
            top_points = cloud[top_idx]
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
            px = int(round(float(np.mean([hits[i][1] for i in top_idx]))))
            py = int(round(float(np.mean([hits[i][2] for i in top_idx]))))
            detections.append(BoxDetection(category, centre, confidence, len(cloud), (px, py)))
        self.last_scan_points = int(sum(len(v) for v in points.values()))
        return detections


class PerceptionWorld:
    """Associate detections with cargo identities and expose box positions."""

    def __init__(self, model, data, cargo, detector: DepthBoxDetector | None = None):
        self.cargo = cargo
        self.detector = detector or DepthBoxDetector(model, data)
        self.positions: dict[int, np.ndarray] = {}
        self.last_seen: dict[int, float] = {}
        self.trusted: set[int] = set()
        self.last_scan_time = -1.0
        self.detections: list[BoxDetection] = []
        self.reset()

    def reset(self) -> None:
        self.positions = {
            c.index: np.asarray(c.initial, dtype=np.float64).copy()
            for c in self.cargo.cargo
        }
        self.last_seen = {c.index: -1.0 for c in self.cargo.cargo}
        self.trusted = set()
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
                if c.index in self.trusted:
                    # A placed box's command pose is more reliable than a
                    # partial view of its top under the carried box.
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
        self.trusted.add(c.index)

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

    def panel_jpeg(self) -> bytes:
        """Small side-by-side RGB-D and depth panel for the dashboard."""
        from PIL import Image, ImageDraw, ImageFont

        detector = self.detector
        rgb = detector.last_rgb.copy()
        depth = detector.last_depth
        h, w = depth.shape
        depth_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        depth_rgb[:] = (4, 7, 12)
        valid = depth > 0.0
        if np.any(valid):
            t = np.clip((depth[valid] - 0.30) / 2.70, 0.0, 1.0)
            # near: warm red/orange; far: blue
            r = 255.0 * (1.0 - t) + 28.0 * t
            g = 90.0 * (1.0 - t) + 110.0 * t
            b = 40.0 * (1.0 - t) + 230.0 * t
            depth_rgb[valid] = np.stack([r, g, b], axis=1).astype(np.uint8)
        gap = 10
        header = 16
        canvas = Image.new("RGB", (w * 2 + gap, h + header), (8, 12, 18))
        canvas.paste(Image.fromarray(rgb), (0, header))
        canvas.paste(Image.fromarray(depth_rgb), (w + gap, header))
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.load_default(size=9)
        except TypeError:  # older Pillow
            font = ImageFont.load_default()
        draw.text((2, 2), "D435i RGB-D / semantic", fill=(150, 220, 240), font=font)
        draw.text((w + gap + 2, 2), "depth 0.3-3.0 m", fill=(150, 220, 240), font=font)
        for det in self.detections:
            if det.confidence < 0.18:
                continue
            px, py = det.pixel
            if not (0 <= px < w and 0 <= py < h):
                continue
            color = tuple(int(255 * c) for c in CATEGORY_RGBA[det.category][:3])
            for ox in (0, w + gap):
                cx, cy = ox + px, header + py
                draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), outline=color, width=1)
                draw.line((cx - 7, cy, cx - 4, cy), fill=color)
                draw.line((cx + 4, cy, cx + 7, cy), fill=color)
            if det.confidence >= 0.50:
                draw.text((px + 6, header + py - 4), det.category[:4],
                          fill=color, font=font)
        import io
        out = io.BytesIO()
        canvas.save(out, format="JPEG", quality=82)
        return out.getvalue()

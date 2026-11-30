"""Render a captured task-race replay into a 1080p60 competition video.

The replay archive (``scripts/capture_task_race.py``) stores 50 Hz model states
plus the controller stage and score.  This script turns it into frames with:

* a smooth three-quarter camera that changes framing per mission stage
  (wide establishing shot, chase during transit, close side view while the
  arms pick and place),
* minimal burned-in text: the stage name, the live rule-book score and a
  depth-camera picture-in-picture,
* sub-frame interpolation so 50 Hz physics becomes true 60 fps motion.

Rendering is offscreen (EGL) and piped straight into x264, so nothing is
written to disk except the final mp4.

    MUJOCO_GL=egl ./scripts/with_project_env.sh python scripts/render_task_race.py \
        --replay build/recordings/task_race_replay.npz \
        --out build/video/task_race_1080p60.mp4
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim.perception import (CAMERA_OFFSET, CATEGORY_RGBA, _camera_basis,  # noqa: E402
                            _category_from_color)

CONTROL_HZ = 50.0

FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_REGULAR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

INK = (240, 244, 250)
MUTED = (176, 190, 206)
ACCENT = (247, 197, 88)

# Per-stage camera framing: distance, elevation, azimuth offset (degrees from
# the robot heading, where 180 = directly behind), look-ahead and look height.
STAGE_CAM = {
    # azimuth offsets are relative to the robot heading: 0 = directly behind
    # the robot looking forward, +90 = camera on the robot's left flank.
    "ready":    dict(dist=6.2, elev=-24.0, azim=22.0, lead=0.0, dz=0.55,
                     anchor=(9.0, 0.05, 0.55)),
    "approach": dict(dist=4.2, elev=-22.0, azim=24.0, lead=0.75, dz=0.33),
    "pick":     dict(dist=3.2, elev=-16.0, azim=-70.0, lead=0.30, dz=0.30),
    "lift":     dict(dist=3.2, elev=-16.0, azim=-70.0, lead=0.30, dz=0.30),
    "haul":     dict(dist=4.4, elev=-24.0, azim=-22.0, lead=0.70, dz=0.33),
    "place":    dict(dist=3.2, elev=-16.0, azim=-70.0, lead=0.30, dz=0.30),
    "return":   dict(dist=4.4, elev=-24.0, azim=14.0, lead=0.70, dz=0.34),
    "finish":   dict(dist=5.8, elev=-26.0, azim=26.0, lead=0.80, dz=0.36),
    "endcard":  dict(dist=9.2, elev=-31.0, azim=26.0, lead=0.80, dz=0.36),
}

# The camera is kept inside the competition boards (x 14.1 / -7.1, y +-3.1) so
# a venue wall can never end up between the lens and the robot.
ARENA_RECT = (-6.5, 13.5, -2.55, 2.55)
MIN_ZOOM = 0.45

STAGE_TEXT = {
    "approach": "APPROACH",
    "pick": "PICK",
    "haul": "HAUL",
    "place": "PLACE",
    "return": "RETURN",
    "finish": "FINISH",
}


def load_replay(path: pathlib.Path) -> dict:
    data = np.load(path)
    meta = json.loads(str(data["meta"]))
    return {
        "qpos": data["qpos"],
        "t": data["t"],
        "stage": data["stage"],
        "carried": data["carried"],
        "score": data["score"],
        "meta": meta,
        "stage_keys": [s["key"] for s in meta["stages"]],
    }


class CameraRig:
    """Stage-driven camera with critically damped smoothing and wall clamping."""

    def __init__(self):
        self.az = None
        self.elev = None
        self.dist = None
        self.lookat = None

    @staticmethod
    def _wrap(a: float) -> float:
        return (a + 180.0) % 360.0 - 180.0

    @staticmethod
    def _clamp(lookat: np.ndarray, off: np.ndarray) -> np.ndarray:
        scale = 1.0
        for axis, lo, hi in ((0, ARENA_RECT[0], ARENA_RECT[1]),
                             (1, ARENA_RECT[2], ARENA_RECT[3])):
            step = float(off[axis])
            if abs(step) < 1e-9:
                continue
            limit = (hi - lookat[axis]) / step if step > 0 else (lo - lookat[axis]) / step
            scale = min(scale, limit)
        return off * max(MIN_ZOOM, min(1.0, scale))

    def _target(self, base_pos, yaw, stage_key, side):
        cfg = STAGE_CAM.get(stage_key, STAGE_CAM["approach"])
        if "anchor" in cfg:
            lookat = np.asarray(cfg["anchor"], dtype=np.float64)
            az = cfg["azim"]
        else:
            lookat = np.array([
                base_pos[0] + math.cos(yaw) * cfg["lead"],
                base_pos[1] + math.sin(yaw) * cfg["lead"],
                cfg["dz"],
            ])
            az = yaw + (cfg["azim"] * side if stage_key in ("pick", "lift", "place")
                        else cfg["azim"])
        el = math.radians(cfg["elev"])
        off = -cfg["dist"] * np.array([
            math.cos(el) * math.cos(math.radians(az)),
            math.cos(el) * math.sin(math.radians(az)),
            math.sin(el),
        ])
        off = self._clamp(lookat, off)
        forward = -off / float(np.linalg.norm(off))
        return (math.degrees(math.atan2(forward[1], forward[0])),
                math.degrees(math.asin(float(np.clip(forward[2], -1.0, 1.0)))),
                float(np.linalg.norm(off)), lookat)

    def reset(self, base_pos, yaw, stage_key, side) -> None:
        az, el, dist, lookat = self._target(base_pos, yaw, stage_key, side)
        self.az, self.elev, self.dist, self.lookat = az, el, dist, lookat

    def update(self, dt: float, base_pos, yaw, stage_key, side):
        az_t, el_t, dist_t, look_t = self._target(base_pos, yaw, stage_key, side)
        if self.az is None:
            self.reset(base_pos, yaw, stage_key, side)
        k_ang = 1.0 - math.exp(-dt / 0.85)
        d_az = self._wrap(az_t - self.az) * k_ang
        d_az = float(np.clip(d_az, -80.0 * dt, 80.0 * dt))
        self.az += d_az
        self.elev += (el_t - self.elev) * (1.0 - math.exp(-dt / 0.9))
        self.dist += (dist_t - self.dist) * (1.0 - math.exp(-dt / 0.75))
        delta = (look_t - self.lookat) * (1.0 - math.exp(-dt / 0.45))
        speed = float(np.linalg.norm(delta)) / max(dt, 1e-6)
        if speed > 4.0:
            delta *= 4.0 / speed
        self.lookat += delta
        return self.lookat, self.az, self.elev, self.dist


class DepthView:
    """The D435i depth camera, ray-cast exactly like ``sim.perception``.

    Renders the semantic RGB-D frame (flat geom colours, one colour per cargo
    class) and the metric depth frame used for the picture-in-picture, plus the
    box-top detections the controller actually works with.
    """

    W, H = 320, 180

    def __init__(self, model, data):
        import mujoco
        from sim.perception import CAMERA_FOV_X, CAMERA_FOV_Y

        self.mujoco = mujoco
        self.model = model
        self.data = data
        self.base_body = model.body("base_link").id
        tx = np.tan(CAMERA_FOV_X * 0.5) * (2.0 * np.arange(self.W) / (self.W - 1) - 1.0)
        ty = np.tan(CAMERA_FOV_Y * 0.5) * (1.0 - 2.0 * np.arange(self.H) / (self.H - 1))
        gx, gy = np.meshgrid(tx, ty)
        dirs = np.stack([np.ones_like(gx), gx, gy], axis=-1).reshape(-1, 3)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        self.dirs_cam = dirs
        self.block_geoms = {
            gid: _category_from_color(model.geom_rgba[gid])
            for gid in range(model.ngeom)
            if (model.geom(gid).name or "").startswith("block_")
        }
        self.block_geoms = {k: v for k, v in self.block_geoms.items() if v}
        self.geomid = np.full(len(dirs), -1, dtype=np.int32)
        self.dist = np.full(len(dirs), -1.0)

    def update(self, base_pos, base_quat):
        from sim.perception import CAMERA_OFFSET, CAMERA_RANGE
        import mujoco

        fwd, right, up = _camera_basis(base_quat)
        M = np.stack([fwd, right, up], axis=1)
        dirs = self.dirs_cam @ M.T
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        origin = np.asarray(base_pos, dtype=np.float64) + M @ np.array(CAMERA_OFFSET)
        self.geomid.fill(-1)
        self.dist.fill(-1.0)
        mujoco.mj_multiRay(self.model, self.data, origin, dirs.ravel(), None, True,
                           int(self.base_body), self.geomid, self.dist, None,
                           len(dirs), CAMERA_RANGE)

        hit = self.geomid >= 0
        depth = np.zeros(len(dirs), dtype=np.float64)
        rgb = np.zeros((len(dirs), 3), dtype=np.float64)
        rgb[:] = (7, 10, 16)
        if np.any(hit):
            idx = np.flatnonzero(hit)
            rgba = self.model.geom_rgba[self.geomid[idx]]
            shade = np.maximum(0.32, 1.0 - 0.22 * self.dist[idx])
            base = rgba[:, :3]
            base = np.where((rgba[:, 3:4] > 0.02), base, np.array([0.42, 0.44, 0.46]))
            rgb[idx] = np.clip(base * 255.0 * shade[:, None], 0, 255)
            depth[idx] = self.dist[idx]

        detections = []
        for gid, category in self.block_geoms.items():
            mask = self.geomid == gid
            if not np.any(mask):
                continue
            cloud = origin + dirs[mask] * self.dist[mask, None]
            top = float(cloud[:, 2].max())
            top_idx = np.flatnonzero(cloud[:, 2] > top - 0.025)
            if top_idx.size < 3:
                top_idx = np.arange(len(cloud))
            pts = cloud[top_idx]
            span = pts[:, :2].max(axis=0) - pts[:, :2].min(axis=0)
            confidence = min(1.0, len(top_idx) / 40.0) * min(
                1.0, float(span[0] * span[1]) / (0.2 * 0.2))
            if confidence < 0.18:
                continue
            pix = np.flatnonzero(mask)[top_idx]
            u = float(np.mean(pix % self.W))
            v = float(np.mean(pix // self.W))
            detections.append((u, v, category, confidence))

        return (rgb.reshape(self.H, self.W, 3).astype(np.uint8),
                depth.reshape(self.H, self.W), detections)


class Overlay:
    """Stage caption, score and depth picture-in-picture."""

    def __init__(self, width, height, scale=1.0):
        self.w, self.h = width, height
        self.scale = scale
        self.bold = ImageFont.truetype(FONT_BOLD, int(52 * scale))
        self.small = ImageFont.truetype(FONT_REGULAR, int(21 * scale))
        self.score_font = ImageFont.truetype(FONT_BOLD, int(46 * scale))
        self.big = ImageFont.truetype(FONT_BOLD, int(84 * scale))
        self.score_small = ImageFont.truetype(FONT_REGULAR, int(20 * scale))
        self.caption = ImageFont.truetype(FONT_REGULAR, int(17 * scale))
        self.sensor_font = ImageFont.truetype(FONT_REGULAR, int(11 * scale))
        self.margin = int(92 * scale)
        self._stage_cache: dict[str, Image.Image] = {}
        self._score_cache: dict[int, Image.Image] = {}

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _text_layer(text: str, font, color, pad: int = 2) -> Image.Image:
        probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        l, t, r, b = probe.textbbox((0, 0), text, font=font, anchor="lt")
        img = Image.new("RGBA", (r - l + pad * 2, b - t + pad * 2), (0, 0, 0, 0))
        ImageDraw.Draw(img).text((pad - l, pad - t), text, font=font, fill=color,
                                 anchor="lt")
        return img

    @staticmethod
    def _shadowed(layer: Image.Image, blur: int = 5, offset=(0, 3), alpha=150):
        shadow = Image.new("RGBA", layer.size, (0, 0, 0, 0))
        shadow.paste((0, 0, 0, alpha), offset, layer)
        shadow = shadow.filter(ImageFilter.GaussianBlur(blur))
        return Image.alpha_composite(shadow, layer)

    def _stage_image(self, text: str) -> Image.Image:
        if text in self._stage_cache:
            return self._stage_cache[text]
        glyph = self._text_layer(text, self.bold, INK + (255,), pad=int(6 * self.scale))
        pad_l = int(26 * self.scale)
        pad_r = int(10 * self.scale)
        img = Image.new("RGBA", (glyph.width + pad_l + pad_r, glyph.height), (0, 0, 0, 0))
        img.alpha_composite(glyph, (pad_l, 0))
        img = self._shadowed(img)
        rule = Image.new("RGBA", (max(3, int(5 * self.scale)), glyph.height - int(12 * self.scale)),
                         ACCENT + (240,))
        img.alpha_composite(rule, (int(9 * self.scale), int(6 * self.scale)))
        self._stage_cache[text] = img
        return img

    def _score_image(self, value: int) -> Image.Image:
        if value in self._score_cache:
            return self._score_cache[value]
        glyph = self._text_layer(f"{value}", self.score_font, INK + (255,),
                                 pad=int(5 * self.scale))
        img = self._shadowed(glyph, blur=4, offset=(0, 2), alpha=140)
        self._score_cache[value] = img
        if len(self._score_cache) > 64:
            self._score_cache.pop(next(iter(self._score_cache)))
        return img

    def result_card(self, score: int, total: int) -> Image.Image:
        if getattr(self, "_card", None) is not None:
            return self._card
        title = self._text_layer("MISSION COMPLETE", self.small, MUTED + (240,), pad=1)
        big = self._text_layer(f"{score}", self.big, INK + (255,), pad=2)
        suffix = self._text_layer(f" / {total}", self.small, MUTED + (225,), pad=1)
        gap = int(10 * self.scale)
        w = max(title.width, big.width + suffix.width + gap)
        h = title.height + int(16 * self.scale) + big.height + int(20 * self.scale)
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        img.alpha_composite(title, ((w - title.width) // 2, 0))
        y = title.height + int(16 * self.scale)
        x0 = (w - (big.width + suffix.width + gap)) // 2
        img.alpha_composite(big, (x0, y))
        img.alpha_composite(suffix, (x0 + big.width + gap,
                                     y + big.height - suffix.height - int(1 * self.scale)))
        rule = Image.new("RGBA", (int(64 * self.scale), max(2, int(3 * self.scale))),
                         ACCENT + (235,))
        img.alpha_composite(rule, ((w - rule.width) // 2, h - rule.height))
        pad_x, pad_y = int(52 * self.scale), int(30 * self.scale)
        plate = Image.new("RGBA", (img.width + pad_x * 2, img.height + pad_y * 2), (0, 0, 0, 0))
        ImageDraw.Draw(plate).rounded_rectangle(
            (0, 0, plate.width - 1, plate.height - 1), radius=int(18 * self.scale),
            fill=(6, 10, 16, 178))
        plate.alpha_composite(img, (pad_x, pad_y))
        self._card = self._shadowed(plate, blur=10, offset=(0, 5), alpha=120)
        return self._card

    # -------------------------------------------------------------- layers
    def sensor_panel(self, semantic: np.ndarray, depth: np.ndarray,
                     detections) -> Image.Image:
        """Two-panel D435i inset: semantic RGB-D with detections + depth map."""
        h, w, _ = semantic.shape
        rgb_img = Image.fromarray(semantic).convert("RGBA")
        draw = ImageDraw.Draw(rgb_img)
        for u, v, category, confidence in detections:
            color = tuple(int(255 * c) for c in CATEGORY_RGBA[category][:3])
            x, y = int(u), int(v)
            # White ring so the marker stays visible on cargo of its own colour.
            draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline=(255, 255, 255, 225), width=2)
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline=color + (255,), width=2)
            label = f"{category[:4]} {confidence:.2f}"
            tw = int(draw.textlength(label, font=self.sensor_font))
            chip_w, chip_h = tw + 24, 16
            cx = x + 9 if x + 9 + chip_w < w else x - 9 - chip_w
            cy = min(max(y - 8, 1), h - chip_h - 1)
            draw.rectangle((cx, cy, cx + chip_w, cy + chip_h), fill=(6, 10, 16, 210))
            draw.rectangle((cx + 3, cy + 6, cx + 9, cy + 12), fill=color + (255,))
            draw.text((cx + 12, cy + 2), label, font=self.sensor_font,
                      fill=(236, 242, 250, 255))

        dep = np.zeros((h, w, 3), dtype=np.uint8)
        dep[:] = (6, 10, 16)
        valid = (depth > 0.05) & (depth < 3.0)
        if np.any(valid):
            t = np.clip((depth[valid] - 0.30) / 2.70, 0.0, 1.0)
            dep[valid] = np.stack([
                255.0 * (1.0 - t) + 28.0 * t,
                90.0 * (1.0 - t) + 110.0 * t,
                40.0 * (1.0 - t) + 230.0 * t,
            ], axis=1).astype(np.uint8)
        depth_img = Image.fromarray(dep).convert("RGBA")

        gap = 6
        head = int(15 * self.scale)
        total = Image.new("RGBA", (w * 2 + gap, h + head), (8, 12, 18, 225))
        total.alpha_composite(rgb_img, (0, head))
        total.alpha_composite(depth_img, (w + gap, head))
        d2 = ImageDraw.Draw(total)
        d2.text((3, 1), "RGB-D / DETECT", font=self.sensor_font, fill=(150, 220, 240))
        d2.text((w + gap + 3, 1), "DEPTH 0.3-3.0 m", font=self.sensor_font,
                fill=(150, 220, 240))
        frame = Image.new("RGBA", (total.width + 4, total.height + 4), (10, 14, 20, 190))
        frame.alpha_composite(total, (2, 2))
        return frame

    def compose(self, frame: Image.Image, stage_text, score, pip: Image.Image | None,
                pip_caption: bool = True) -> None:
        if stage_text:
            stage_img = self._stage_image(stage_text)
            frame.paste(stage_img, (self.margin, self.h - self.margin - stage_img.height), stage_img)

        score_img = self._score_image(int(score))
        total = self._total_label
        group_w = score_img.width + total.width - int(10 * self.scale)
        sx = self.w - self.margin - group_w
        sy = self.margin - int(18 * self.scale)
        frame.paste(score_img, (sx, sy), score_img)
        frame.paste(total, (sx + score_img.width - int(10 * self.scale),
                            sy + score_img.height - total.height - int(6 * self.scale)), total)
        caption_x = self.w - self.margin - self._score_caption.width
        frame.paste(self._score_caption,
                    (caption_x, sy - self._score_caption.height - int(2 * self.scale)),
                    self._score_caption)

        if pip is not None:
            px = self.w - self.margin - pip.width
            py = self.h - self.margin - pip.height
            frame.paste(pip, (px, py), pip)


def build_static_overlay(overlay: Overlay, total: int) -> None:
    overlay._score_caption = overlay._shadowed(
        overlay._text_layer("SCORE", overlay.small, MUTED + (235,), pad=1),
        blur=4, offset=(0, 2), alpha=130)
    overlay._total_label = overlay._shadowed(
        overlay._text_layer(f" / {total}", overlay.small, MUTED + (215,), pad=1),
        blur=4, offset=(0, 2), alpha=120)
    overlay._pip_caption = overlay._shadowed(
        overlay._text_layer("D435i \u00b7 DEPTH  0.3-3.0 m", overlay.caption,
                            MUTED + (225,), pad=1), blur=4, offset=(0, 2), alpha=120)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", default=str(ROOT / "build/recordings/task_race_replay.npz"))
    parser.add_argument("--out", default=str(ROOT / "build/video/task_race_1080p60.mp4"))
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed factor")
    parser.add_argument("--supersample", type=float, default=2.0)
    parser.add_argument("--intro", type=float, default=2.4, help="seconds of pre-start footage")
    parser.add_argument("--outro", type=float, default=4.5, help="seconds held after the run")
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--preset", default="slow")
    parser.add_argument("--pip", default="on", choices=["on", "off"])
    parser.add_argument("--preview", default="", help="render only SRC-END seconds, e.g. 4:8")
    parser.add_argument("--preview-dir", default=str(ROOT / "build/video/preview"))
    parser.add_argument("--fovy", type=float, default=32.0)
    args = parser.parse_args()

    import mujoco
    from sim.config import SCENE
    from sim.perception import CAMERA_OFFSET, CAMERA_PITCH

    replay = load_replay(pathlib.Path(args.replay))
    qpos, stage_ids = replay["qpos"], replay["stage"]
    score_series = replay["score"]
    stage_keys = replay["stage_keys"]
    ticks = len(qpos)

    # Merge the very short LIFT state into PICK so the caption cannot flicker.
    keys = [stage_keys[i] for i in stage_ids]
    keys = ["pick" if k == "lift" else k for k in keys]

    first_motion = next((i for i, k in enumerate(keys) if k != "ready"), 0)
    start_tick = max(0, first_motion - int(args.intro * CONTROL_HZ))
    end_tick = ticks - 1
    span_ticks = end_tick - start_tick
    run_seconds = span_ticks / CONTROL_HZ
    body_frames = int(round(run_seconds / args.speed * args.fps))
    tail_frames = int(round(args.outro * args.fps))
    total_frames = body_frames + tail_frames

    width, height = args.width, args.height
    rw, rh = int(round(width * args.supersample)), int(round(height * args.supersample))

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    # A little more headlight and ambient than the interactive viewer so the
    # robot and cargo stay legible on a phone screen.
    model.vis.headlight.diffuse[:] = 0.58
    model.vis.headlight.ambient[:] = 0.24
    model.vis.global_.offwidth = rw
    model.vis.global_.offheight = rh
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, rh, rw)
    sensor_view = DepthView(model, data) if args.pip == "on" else None

    base_id = model.body("base_link").id
    wrist_ids = [model.body("arm_L_wrist").id, model.body("arm_R_wrist").id]

    overlay = Overlay(width, height)
    build_static_overlay(overlay, int(round(replay["meta"]["score"]["max"])))

    # First camera pose is seeded from the opening frame.
    data.qpos[:] = qpos[start_tick]
    mujoco.mj_forward(model, data)
    rig = CameraRig()
    base = data.xpos[base_id].copy()
    xmat = data.xmat[base_id].reshape(3, 3)
    yaw0 = math.atan2(xmat[1, 0], xmat[0, 0])
    rig.reset(base, yaw0, keys[start_tick], 1.0)

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    preview = False
    p_from, p_to = 0.0, 0.0
    if args.preview:
        preview = True
        a, b = args.preview.split(":")
        p_from, p_to = float(a), float(b)
        out_dir = pathlib.Path(args.preview_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        frames_out = []

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    encoder = None
    if not preview:
        import imageio_ffmpeg
        encoder = subprocess.Popen(
            [
                imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                "-r", str(args.fps), "-i", "-",
                "-an", "-c:v", "libx264", "-preset", args.preset, "-crf", str(args.crf),
                "-profile:v", "high", "-level", "4.2", "-pix_fmt", "yuv420p",
                "-g", "120", "-movflags", "+faststart", str(out),
            ],
            stdin=subprocess.PIPE,
        )
        print(f"[render] {width}x{height}@{args.fps} speed={args.speed} "
              f"frames={total_frames} ({run_seconds:.1f} s of run) -> {out}", flush=True)

    pip_img = None
    pip_every = max(1, int(round(args.fps / 10.0)))
    fade_in = int(0.7 * args.fps)
    fade_out = int(0.9 * args.fps)
    dt_video = 1.0 / args.fps

    for frame_index in range(total_frames):
        video_t = frame_index / args.fps
        if frame_index < body_frames:
            pos = start_tick + (frame_index / args.fps) * args.speed * CONTROL_HZ
            pos = min(pos, float(end_tick))
        else:
            pos = float(end_tick)
        i0 = int(math.floor(pos))
        frac = pos - i0
        i1 = min(i0 + 1, ticks - 1)
        data.qpos[:] = qpos[i0] * (1.0 - frac) + qpos[i1] * frac
        mujoco.mj_forward(model, data)

        base = data.xpos[base_id].copy()
        xmat = data.xmat[base_id].reshape(3, 3)
        yaw = math.atan2(xmat[1, 0], xmat[0, 0])
        # The working arm is the one whose cup is furthest from the body.
        d0 = float(np.linalg.norm(data.xpos[wrist_ids[0]][:2] - base[:2]))
        d1 = float(np.linalg.norm(data.xpos[wrist_ids[1]][:2] - base[:2]))
        side = 1.0 if d0 >= d1 else -1.0

        stage_key = keys[int(round(pos))]
        if frame_index >= body_frames:
            stage_key = "endcard"
        lookat, azim, elev, dist = rig.update(dt_video, base, yaw, stage_key, side)

        if preview and not (p_from <= video_t <= p_to):
            continue

        cam.lookat[:] = lookat
        cam.azimuth = azim
        cam.elevation = elev
        cam.distance = dist
        model.vis.global_.fovy = args.fovy
        renderer.update_scene(data, camera=cam)
        frame = renderer.render()
        image = Image.fromarray(frame)
        if args.supersample >= 2 and abs(args.supersample - round(args.supersample)) < 1e-6:
            image = image.reduce(int(round(args.supersample)))
        else:
            image = image.resize((width, height), Image.LANCZOS)

        if sensor_view is not None and frame_index % pip_every == 0 and frame_index < body_frames:
            semantic, depth_frame, detections = sensor_view.update(
                base, data.xquat[base_id])
            pip_img = overlay.sensor_panel(semantic, depth_frame, detections)

        caption = STAGE_TEXT.get(stage_key, "")
        final_score = int(round(score_series[end_tick]))
        if frame_index < body_frames:
            overlay.compose(image, caption, score_series[int(round(pos))], pip_img,
                            pip_caption=True)
        else:
            # End card: dim the wide shot and show the rule-book result.
            t_out = (frame_index - body_frames) / args.fps
            alpha = min(1.0, t_out / 0.6)
            dim = int(110 * alpha)
            shade = Image.new("RGBA", image.size, (4, 7, 12, dim))
            image = Image.alpha_composite(image.convert("RGBA"), shade).convert("RGB")
            card = overlay.result_card(final_score, int(round(replay["meta"]["score"]["max"])))
            mask = card.split()[3].point(lambda v: int(v * alpha))
            image.paste(card, ((width - card.width) // 2, int(height * 0.73) - card.height // 2),
                        mask)

        if frame_index < fade_in:
            k = frame_index / fade_in
            image = Image.fromarray((np.asarray(image, dtype=np.float32) * k).astype(np.uint8))
        elif frame_index >= total_frames - fade_out:
            k = (total_frames - frame_index - 1) / fade_out
            image = Image.fromarray((np.asarray(image, dtype=np.float32) * k).astype(np.uint8))

        if preview:
            path = out_dir / f"preview_{frame_index:05d}.png"
            image.save(path)
            frames_out.append(path)
        else:
            encoder.stdin.write(np.ascontiguousarray(np.asarray(image)).tobytes())

        if frame_index % 300 == 0:
            stage_txt = caption or "-"
            print(f"[render] frame {frame_index}/{total_frames} t={video_t:6.1f}s "
                  f"stage={stage_txt} score={int(score_series[int(round(pos))])}", flush=True)

    if preview:
        print(f"[render] preview frames: {len(frames_out)} in {args.preview_dir}", flush=True)
    else:
        encoder.stdin.close()
        encoder.wait(timeout=600)
        if encoder.returncode != 0:
            raise RuntimeError(f"ffmpeg exited with {encoder.returncode}")
        size = out.stat().st_size / 1e6
        print(f"[render] saved {out} ({size:.1f} MB, {total_frames} frames, "
              f"{total_frames / args.fps:.1f} s)", flush=True)
    renderer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

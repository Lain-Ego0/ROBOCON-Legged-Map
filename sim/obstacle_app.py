"""Obstacle-course front-end: reference-trajectory tracking on rough terrain.

This simulator is deliberately separate from the logistics mission:

* its own compiled scene (field + robot, **no arms, no cargo, no welds**),
* its own policy (rough-terrain checkpoint, 47x5 blind observation),
* its own page (`obstacle.html`) and port (8732),
* its own control stack: a manually authored reference route plus an elevation
  map built from LiDAR and depth points, which modulates speed and steers
  around impassable steps.

Shared with the mission: the MuJoCo scene builder, the policy driver, the GLIM
LiDAR-inertial pipeline, the HTTP layer and the WASM viewer.

Run:
    python -m sim.obstacle_app --port 8732
"""
from __future__ import annotations

import argparse
import gzip
import math
import os
import pathlib
import struct
import threading
import time
from collections import deque
from http.server import ThreadingHTTPServer

import mujoco
import numpy as np

from . import scene as scene_builder
from .config import (
    ASSETS, CMD_LIMITS, ELEVATION_RESOLUTION, HOST, OBSTACLE_LIDAR_RAYS, OBSTACLE_PORT,
    OBSTACLE_ROUTE_FILE, POLICY_OBSTACLE, START_OBSTACLE_COURSE,
)
from .glim_bridge import GLIMBridge
from .localization import GLIMLocalizer, LidarScanner, LidarScanner3D
from .minimap import render as render_map
from .planning import OccupancyGrid
from .robot import SdogPolicy
from .route import ReferenceRoute, RouteTracker
from .state import SimState
from .terrain import DepthCloud, ElevationMap
from .web_server import SimHTTPHandler

POSE_MAGIC = 0x52424F50  # "RBOP"
MJB = ASSETS / "scene_obstacle.mjb"
MJB_GZ = ASSETS / "scene_obstacle.mjb.gz"


class ObstacleSimulator(threading.Thread):
    PAGE = "obstacle.html"

    def __init__(self, state: SimState, args):
        super().__init__(name="robocon-obstacle", daemon=True)
        self.state = state
        self.args = args
        self.started = False
        self.spawn = START_OBSTACLE_COURSE
        self.map_png = b""
        self.last_telemetry = 0.0
        self.last_scan = -1.0
        self.scan_clock = 0.0
        self._last_command = np.zeros(3, dtype=np.float32)
        self.distance = 0.0
        self.last_gt = None
        self.gt_history: deque = deque(maxlen=600)
        self.wall_start = time.monotonic()
        self.tick_durations: deque = deque(maxlen=400)
        self.tick_overruns = 0
        self.control_hz = 0.0
        self.logs: deque = deque(maxlen=40)
        self._glim_guard_reason: str | None = None
        self._last_glim_pose: np.ndarray | None = None
        self._glim_anchor: np.ndarray | None = None
        self.glim_path: deque = deque(maxlen=600)
        self.terrain_guard = {"rise": 0.0, "drop": 0.0, "known": 0.0, "blocked": False,
                              "scale": 1.0}
        self.depth_clock = 0.0

    # ------------------------------------------------------------------ setup
    def _scene_path(self) -> pathlib.Path:
        sources = (scene_builder.FIELD, scene_builder.ROBOT,
                   pathlib.Path(scene_builder.__file__), pathlib.Path(__file__))
        target = scene_builder.SCENE_OBSTACLE
        if not target.exists() or target.stat().st_mtime < max(p.stat().st_mtime for p in sources):
            scene_builder.build("obstacle")
        return target

    def load(self):
        scene_path = self._scene_path()
        self.model = mujoco.MjModel.from_xml_path(str(scene_path))
        model = self.model
        model.opt.timestep = 0.002
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
        model.opt.iterations = 100
        if hasattr(model.opt, "ls_iterations"):
            model.opt.ls_iterations = 50
        self.data = mujoco.MjData(model)
        if not POLICY_OBSTACLE.exists():
            raise FileNotFoundError(
                f"rough policy missing: {POLICY_OBSTACLE} (copy policy.onnx from the "
                "sdog_supermimic rough run into sim/assets/)")
        self.robot = SdogPolicy(model, self.data, POLICY_OBSTACLE)
        self.grid = OccupancyGrid(model, self.data)
        self.lidar = LidarScanner(model, self.data)
        self.lidar3d = LidarScanner3D(model, self.data, rays_per_scan=OBSTACLE_LIDAR_RAYS)
        self.imu_accel_adr, self.imu_gyro_adr = self._sensor_addresses(model)
        self.elevation = ElevationMap(ELEVATION_RESOLUTION)
        self.depth = DepthCloud(model, self.data)
        route_path = pathlib.Path(getattr(self.args, "route", None) or OBSTACLE_ROUTE_FILE)
        self.route = ReferenceRoute.from_json(route_path)
        self.tracker = RouteTracker(self.route)
        self.localizer = GLIMLocalizer(self.spawn[:2], 0.0)
        self._prepare_scene_binary()
        root = pathlib.Path(__file__).resolve().parents[1]
        glim_build_dir = pathlib.Path(
            os.environ.get("ROBOCON_GLIM_BUILD_DIR", root / "build/glim-conda-runtime"))
        if not glim_build_dir.is_absolute():
            glim_build_dir = root / glim_build_dir
        self.glim_bridge = GLIMBridge(
            glim_build_dir / "mujoco_glim_bridge", root / "slam3d/config", glim_build_dir)
        self.glim_pose = None
        self.glim_stamp = None
        self.glim_alignment = None
        self.glim_generation = self.glim_bridge.generation
        self.imu_pending = []
        self.state.config = self._config()
        self.state.map_png = render_map(model, self.data)
        self._reset_runtime(first=True)

    def _prepare_scene_binary(self):
        try:
            if not MJB.exists() or MJB.stat().st_mtime < self._scene_path().stat().st_mtime:
                mujoco.mj_saveModel(self.model, str(MJB), None)
            scene_bytes = MJB.read_bytes()
            if not MJB_GZ.exists() or MJB_GZ.stat().st_mtime < MJB.stat().st_mtime:
                MJB_GZ.write_bytes(gzip.compress(scene_bytes, compresslevel=6))
            self.state.scene_bytes = scene_bytes
            self.state.scene_gzip = MJB_GZ.read_bytes()
            self.state.scene_version = int(MJB.stat().st_mtime)
            print(f"[obstacle] browser scene: {MJB.name} {len(scene_bytes)/1e6:.1f} MB "
                  f"({len(self.state.scene_gzip)/1e6:.1f} MB gzip)", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[obstacle] scene export failed: {type(exc).__name__}: {exc}", flush=True)
            self.state.scene_bytes = b""
            self.state.scene_gzip = b""

    def _config(self):
        from .config import (CATEGORIES, CATEGORY_COLORS, CAMERA_PRESETS, LIDAR3D_CHANNELS,
                             LIDAR3D_MAX_RANGE, LIDAR3D_PROFILE, LIDAR3D_RAYS_PER_SCAN,
                             LIDAR3D_SCAN_HZ, MISSION_SECONDS)

        return {
            "mode": "obstacle",
            "title": "障碍赛 · 参考轨迹跟踪",
            "categories": [{"id": c, "color": CATEGORY_COLORS[c]} for c in CATEGORIES],
            "camera": CAMERA_PRESETS,
            "bounds": [-7.35, 14.35, -3.15, 3.15],
            "mission_seconds": MISSION_SECONDS,
            "policy": POLICY_OBSTACLE.name,
            "policy_note": "S-Dog SuperMimic rough, 47 obs x 5 history, blind",
            "route": self.route.to_dict(),
            "elevation": {"resolution": ELEVATION_RESOLUTION,
                          "bounds": list(terrain_bounds())},
            "lidar3d": {"profile": f"obstacle({OBSTACLE_LIDAR_RAYS})", "channels": LIDAR3D_CHANNELS,
                        "scan_hz": LIDAR3D_SCAN_HZ, "rays_per_scan": OBSTACLE_LIDAR_RAYS,
                        "max_range_m": LIDAR3D_MAX_RANGE},
            "map_url": "/map.png",
            "scene_url": "/scene.mjb",
            "scene_version": self.state.scene_version,
            "renderer": "mujoco-wasm+three",
            "nq": int(self.model.nq),
        }

    @staticmethod
    def _sensor_addresses(model):
        acc = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_accel")
        gyro = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
        if acc < 0 or gyro < 0:
            raise ValueError("obstacle scene must define imu_accel and imu_gyro")
        return int(model.sensor_adr[acc]), int(model.sensor_adr[gyro])

    def _reset_runtime(self, first: bool = False):
        self.state.reset_id = (self.state.reset_id + 1) & 0xFFFFFFFF
        self.robot.reset(self.spawn, 0.0)
        for _ in range(30):
            mujoco.mj_step(self.model, self.data)
        self.elevation.reset()
        self.tracker.reset()
        self.localizer.reset(self.spawn[:2], 0.0)
        self.started = False
        self.distance = 0.0
        self.last_gt = None
        self.gt_history.clear()
        self.last_scan = -1.0
        self.scan_clock = 0.0
        self.depth_clock = 0.0
        self.lidar3d.reset()
        self.imu_pending.clear()
        self.glim_pose = None
        self.glim_stamp = None
        self.glim_alignment = None
        self._last_glim_pose = None
        self._glim_anchor = None
        self.glim_path.clear()
        self._glim_guard_reason = None
        self._last_command = np.zeros(3, dtype=np.float32)
        self.logs.clear()
        self._log("障碍赛就绪 · 参考轨迹已加载")
        if not first and hasattr(self, "glim_bridge"):
            self.glim_generation = self.glim_bridge.reset()
        with self.state.lock:
            self.state.error = None
        self._publish_pose()

    def _log(self, text: str):
        self.logs.append({"t": round(float(self.data.time), 1), "text": text})

    # -------------------------------------------------------------------- loop
    def run(self):
        try:
            if not hasattr(self, "model"):
                self.load()
        except Exception as exc:  # noqa: BLE001
            with self.state.lock:
                self.state.error = f"init: {type(exc).__name__}: {exc}"
            print(f"[obstacle] init failed: {type(exc).__name__}: {exc}", flush=True)
            return
        dt = 0.02
        next_tick = time.perf_counter()
        try:
            while not self.state.stop.is_set():
                if self.state.reset_requested:
                    with self.state.lock:
                        self.state.reset_requested = False
                    self._reset_runtime()
                if self.state.paused:
                    time.sleep(0.02)
                    next_tick = time.perf_counter()
                    continue
                now = time.perf_counter()
                if now < next_tick:
                    time.sleep(min(next_tick - now, 0.004))
                    continue
                if now - next_tick > 0.12:
                    next_tick = now
                tick_started = time.perf_counter()
                self._tick(dt)
                elapsed = time.perf_counter() - tick_started
                self.tick_durations.append(elapsed)
                if elapsed > dt:
                    self.tick_overruns += 1
                if len(self.tick_durations) >= 50:
                    self.control_hz = 1.0 / (sum(self.tick_durations) / len(self.tick_durations))
                next_tick += dt
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            with self.state.lock:
                self.state.error = f"runtime: {type(exc).__name__}"
        finally:
            self.state.stop.set()
            if hasattr(self, "glim_bridge"):
                self.glim_bridge.close()

    # ------------------------------------------------------------------- tick
    def _capture_sensors(self):
        stamp = float(self.data.time)
        accel = self.data.sensordata[self.imu_accel_adr:self.imu_accel_adr + 3].copy()
        gyro = self.data.sensordata[self.imu_gyro_adr:self.imu_gyro_adr + 3].copy()
        self.imu_pending.append((stamp, accel, gyro))
        scan = self.lidar3d.capture_step(stamp)
        if scan is not None:
            self._integrate_scan(scan)
            if self.glim_bridge.submit(self.imu_pending, scan):
                self.imu_pending = []

    def _integrate_scan(self, scan):
        start, points, end = scan
        if len(points) == 0:
            return
        site = self.lidar3d.site_id
        pos = self.data.site_xpos[site].copy()
        rot = self.data.site_xmat[site].reshape(3, 3)
        world = points[:, :3] @ rot.T + pos
        base = self.data.qpos[self.robot.qpos_adr:self.robot.qpos_adr + 2]
        self.elevation.integrate(world, base_xy=base, min_range=0.32)

    def _update_localization(self, dt: float):
        bridge = self.glim_bridge
        if bridge.generation != self.glim_generation:
            self.glim_generation = bridge.generation
            self.glim_pose = None
            self.glim_stamp = None
            self.glim_alignment = None
            self._last_glim_pose = None
            self._glim_guard_reason = None
        if self.state.relocalize_requested:
            self.state.relocalize_requested = False
            self._last_glim_pose = None
            self._glim_guard_reason = None
        age = math.inf if self.glim_stamp is None else max(0.0, float(self.data.time) - self.glim_stamp)
        valid = self.glim_pose is not None and age <= 0.75 and self._guard()
        pose = self.glim_pose if valid else self.localizer.pose
        if valid and age > 0.0:
            ahead = min(age, 0.30)
            vx, vy = self.robot.world_velocity()[:2]
            yaw = self.glim_pose[2] + self.robot.yaw_rate_world() * ahead
            pose = np.array([self.glim_pose[0] + vx * ahead, self.glim_pose[1] + vy * ahead,
                             (yaw + math.pi) % (2.0 * math.pi) - math.pi])
        return pose, valid, age

    def _guard(self) -> bool:
        if self.glim_pose is None:
            return False
        x, y = float(self.glim_pose[0]), float(self.glim_pose[1])
        if not (-7.35 <= x <= 14.35 and -3.15 <= y <= 3.15):
            self._glim_guard_reason = f"GLIM 越界 ({x:.2f},{y:.2f})"
            return False
        if self._last_glim_pose is not None:
            jump = float(np.linalg.norm(self.glim_pose[:2] - self._last_glim_pose[:2]))
            if jump > 0.9:
                self._glim_guard_reason = f"GLIM 位姿跳变 {jump:.2f} m"
                return False
        self._last_glim_pose = self.glim_pose.copy()
        self._glim_guard_reason = None
        return True

    def _ingest_glim(self):
        for record in self.glim_bridge.drain_poses():
            if record.get("generation") != self.glim_generation:
                continue
            raw = np.asarray(record["pose"], dtype=np.float64)
            self.glim_stamp = float(record["stamp"])
            yaw_est = math.atan2(
                2.0 * (raw[6] * raw[5] + raw[3] * raw[4]),
                1.0 - 2.0 * (raw[4] ** 2 + raw[5] ** 2))
            if self.glim_alignment is None:
                angle = -yaw_est
                c, s = math.cos(angle), math.sin(angle)
                aligned = np.array([c * raw[0] - s * raw[1], s * raw[0] + c * raw[1]])
                anchor = (self._glim_anchor[:2] if self._glim_anchor is not None
                          else self.localizer.pose[:2])
                self.glim_alignment = (angle, anchor[0] - aligned[0], anchor[1] - aligned[1])
            angle, tx, ty = self.glim_alignment
            c, s = math.cos(angle), math.sin(angle)
            self.glim_pose = np.array([
                c * raw[0] - s * raw[1] + tx,
                s * raw[0] + c * raw[1] + ty,
                (yaw_est + angle + math.pi) % (2.0 * math.pi) - math.pi,
            ])
            self._glim_anchor = self.glim_pose.copy()
            if (not self.glim_path
                    or math.hypot(self.glim_pose[0] - self.glim_path[-1][0],
                                  self.glim_pose[1] - self.glim_path[-1][1]) > 0.1):
                self.glim_path.append((float(self.glim_pose[0]), float(self.glim_pose[1])))

    def _terrain_speed(self, pose: np.ndarray) -> float:
        """Slow down when the reference line leaves the traversable envelope."""
        look = self.route.point_at(min(self.route.length, self.tracker.s + 0.9))
        base_h = self.elevation.height_at(float(pose[0]), float(pose[1]), unknown=0.0)
        report = self.elevation.step_report((float(pose[0]), float(pose[1])), look, base_h)
        scale = 1.0
        if report["known"] < 0.25:
            scale = 0.75                      # unknown terrain: be cautious
        if report["rise"] > 0.18:
            scale = 0.5
        if report["rise"] > 0.30:
            scale = 0.0
        if report["drop"] > 0.30:
            scale = min(scale, 0.55)
        report["scale"] = scale
        self.terrain_guard = report
        return scale

    def _publish_pose(self):
        d = self.data
        qpos = np.asarray(d.qpos, dtype=np.float32).tobytes()
        mocap_pos = np.asarray(d.mocap_pos, dtype=np.float32).tobytes()
        mocap_quat = np.asarray(d.mocap_quat, dtype=np.float32).tobytes()
        with self.state.pose_lock:
            self.state.pose_seq = (self.state.pose_seq + 1) & 0xFFFFFFFF
            header = struct.pack("<IIId", POSE_MAGIC, self.state.pose_seq,
                                 self.state.reset_id, float(d.time))
            self.state.pose_packet = header + qpos + mocap_pos + mocap_quat
            self.state.pose_time = time.monotonic()

    def _tick(self, dt: float):
        pose, glim_valid, glim_age = self._update_localization(dt)
        if self.started and glim_valid:
            scale = self._terrain_speed(pose)
            cmd, info = self.tracker.command(pose, speed_scale=scale)
        else:
            _, info = self.tracker.command(pose, speed_scale=0.0)
            info["done"] = self.tracker.done
            cmd = np.zeros(3, dtype=np.float32)
        cmd = np.asarray(cmd, dtype=np.float32).copy()
        self._last_command = cmd.copy()
        cmd[0] = float(np.clip(cmd[0], -CMD_LIMITS[0], CMD_LIMITS[0]))
        cmd[1] = float(np.clip(cmd[1], -CMD_LIMITS[1], CMD_LIMITS[1]))
        cmd[2] = float(np.clip(cmd[2], -CMD_LIMITS[2], CMD_LIMITS[2]))
        self.robot.infer_step(cmd, post_step=self._capture_sensors)
        self.depth_clock += dt
        if self.depth_clock >= 0.1:
            self.depth_clock = 0.0
            pos, quat, _ = self.robot.pose()
            cloud = self.depth.scan(pos, quat)
            base = self.data.qpos[self.robot.qpos_adr:self.robot.qpos_adr + 2]
            self.elevation.integrate(cloud, base_xy=base, min_range=0.28)
        self._ingest_glim()
        pos, quat, yaw = self.robot.pose()
        gt = np.array([pos[0], pos[1], yaw], dtype=np.float64)
        self.gt_history.append((float(self.data.time), float(pos[0]), float(pos[1]), float(yaw)))
        self.localizer.predict(dt, self.robot.body_velocity(), self.robot.yaw_rate_world())
        self.scan_clock += dt
        if self.scan_clock - self.last_scan >= 0.1 - 1e-9:
            scan = self.lidar.scan(pos, yaw)
            self.localizer.update(scan, gt)
            self.last_scan = self.scan_clock
        if self.last_gt is not None:
            self.distance += math.hypot(pos[0] - self.last_gt[0], pos[1] - self.last_gt[1])
        self.last_gt = (pos[0], pos[1])
        self._last_info = info
        self._publish_pose()
        now = time.monotonic()
        if now - self.last_telemetry >= 0.10:
            self.last_telemetry = now
            self._publish_telemetry(pose, glim_valid, glim_age, info)

    # -------------------------------------------------------------- telemetry
    def _publish_telemetry(self, pose, glim_valid, glim_age, info):
        st = self.state
        pos, quat, yaw = self.robot.pose()
        gt = np.array([pos[0], pos[1], yaw], dtype=np.float64)
        elevation = self.elevation
        # rows = world y, cols = world x so the dashboard can draw it directly
        grid = np.asarray(elevation.downsampled(160, 64), dtype=float).T.tolist()
        known = float(np.mean(elevation.hits > 0))
        telemetry = {
            "ok": True,
            "mode": "obstacle",
            "server_time": time.time(),
            "paused": st.paused,
            "started": self.started,
            "sim_time": round(float(self.data.time), 2),
            "wall_time": round(time.monotonic() - self.wall_start, 1),
            "control_hz": round(float(self.control_hz), 1),
            "control_overruns": int(self.tick_overruns),
            "error": st.error,
            "renderer": "mujoco-wasm+three",
            "robot": {
                "gt": [round(float(gt[0]), 3), round(float(gt[1]), 3),
                       round(float((gt[2] + math.pi) % (2 * math.pi) - math.pi), 3)],
                "est": [round(float(pose[0]), 3), round(float(pose[1]), 3),
                        round(float((pose[2] + math.pi) % (2 * math.pi) - math.pi), 3)],
                "z": round(float(pos[2]), 3),
                "tilt": round(self.robot.tilt(), 1),
                "fallen": self.robot.fallen(),
                "velocity": [round(float(v), 2) for v in self.robot.body_velocity()[:2]],
                "command": [round(float(v), 2) for v in self._last_command],
            },
            "loc": {
                "status": "TRACKING" if glim_valid else "STALE",
                "guard": self._glim_guard_reason,
                "glim_valid": bool(glim_valid),
                "glim_pose": None if self.glim_pose is None else [round(float(v), 4) for v in self.glim_pose],
                "glim_stamp": self.glim_stamp,
                "glim_age_ms": None if not math.isfinite(glim_age) else round(glim_age * 1000.0, 1),
                "glim_error": None if self.glim_pose is None else round(float(math.hypot(
                    self.glim_pose[0] - gt[0], self.glim_pose[1] - gt[1])), 4),
                "glim_status": self.glim_bridge.status(),
                "glim_trajectory": [[round(float(x), 2), round(float(y), 2)]
                                    for x, y in list(self.glim_path)[-240:]],
                "glim_latency_ms": None if self.glim_stamp is None else round(
                    max(0.0, self.data.time - self.glim_stamp) * 1000.0, 1),
                "scan": [[round(float(p[0]), 3), round(float(p[1]), 3)]
                         for p in self.localizer.last_scan[::max(1, len(self.localizer.last_scan) // 140)]],
            },
            "route": {
                "name": self.route.name,
                "progress": info["progress"],
                "remain": info["remain"],
                "total": round(self.route.length, 2),
                "cross_track": info["cross_track"],
                "heading_error": info["heading_error"],
                "lookahead": info["lookahead"],
                "done": info["done"],
                "points": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in self.route.points[::2]],
            },
            "terrain": {
                "resolution": ELEVATION_RESOLUTION,
                "known_ratio": round(known, 3),
                "rise": round(float(self.terrain_guard.get("rise", 0.0)), 3),
                "drop": round(float(self.terrain_guard.get("drop", 0.0)), 3),
                "blocked": bool(self.terrain_guard.get("blocked", False)),
                "speed_scale": round(float(self.terrain_guard.get("scale", 1.0)), 2),
                "grid": grid,
                "rows": len(grid),
                "cols": len(grid[0]) if grid else 0,
            },
            "policy": POLICY_OBSTACLE.name,
            "logs": list(self.logs)[-12:],
            "stats": {"distance": round(self.distance, 2),
                      "glim_scans": self.glim_bridge.status().get("processed_scans", 0),
                      "dropped": self.glim_bridge.status().get("dropped_scans", 0)},
        }
        with st.lock:
            st.telemetry = telemetry

    # -------------------------------------------------------------------- API
    def api_post(self, path, payload):
        if path == "/api/obstacle":
            action = payload.get("action")
            with self.state.lock:
                if action == "start":
                    if self.tracker.done:
                        return {"error": "参考轨迹已完成，请先重置"}, 409
                    self.started = True
                    self.state.paused = False
                    self._log("参考轨迹跟踪启动")
                elif action == "pause":
                    self.state.paused = True
                elif action == "resume":
                    self.state.paused = False
                elif action == "reset":
                    self.state.reset_requested = True
                    self.state.paused = False
                elif action == "relocalize":
                    self.state.relocalize_requested = True
            return {"ok": True}, 200
        return None


def terrain_bounds():
    from .terrain import FIELD_BOUNDS
    return FIELD_BOUNDS


def main():
    parser = argparse.ArgumentParser(description="ROBOCON 2027 obstacle-course simulator")
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=OBSTACLE_PORT)
    parser.add_argument("--route", default=None, help="reference route JSON")
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    state = SimState()
    sim = ObstacleSimulator(state, args)
    sim.load()
    httpd = ThreadingHTTPServer((args.host, args.port), SimHTTPHandler)
    httpd.daemon_threads = True
    httpd.state = state
    httpd.sim = sim
    sim.start()
    url = f"http://{args.host}:{args.port}/"
    print(f"[obstacle] ROBOCON 2027 obstacle simulator ready: {url}", flush=True)
    print(f"[obstacle] policy: {POLICY_OBSTACLE}", flush=True)
    try:
        httpd.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        state.stop.set()
        httpd.shutdown()
        sim.join(timeout=3.0)
        httpd.server_close()


if __name__ == "__main__":
    main()

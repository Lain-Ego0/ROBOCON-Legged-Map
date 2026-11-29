"""ROBOCON 2027 S-Dog obstacle / logistics simulator web application.

Run:
    python -m sim.app --port 8731
"""
from __future__ import annotations

import argparse
import gzip
import json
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
from .state import SimState
from .web_server import SimHTTPHandler as Handler
from .arms import ArmController
from .cargo import CargoManager
from .config import (
    ARM_CARRY_BOX, ARM_CUP_OFFSET, ARM_LINK_FORE, ARM_LINK_UPPER, ASSETS, CAMERA_PRESETS,
    CARGO_HALF_SIZE, CARGO_MASS, CATEGORIES, CATEGORY_COLORS, CATEGORY_ZH,
    CMD_LIMITS, HOST, HOME, HOME_ORDER, LIDAR3D_CHANNELS, LIDAR3D_MAX_RANGE,
    LIDAR3D_NOISE_STD, LIDAR3D_PROFILE, LIDAR3D_RAYS_PER_SCAN, LIDAR3D_SCAN_HZ,
    MISSION_SECONDS, OBSTACLE_CHECKPOINT_RADIUS, OBSTACLE_ROUTE, POLICY, PORT,
    ELEVATION_RESOLUTION, LIDAR3D_RAYS_PER_SCAN, OBSTACLE_LIDAR_RAYS, OBSTACLE_ROUTE_FILE,
    POLICY_OBSTACLE, SCENE, START_LOGISTICS, START_MANUAL, START_OBSTACLE, STORAGE, TREE, WEB,
)
from .glim_bridge import GLIMBridge
from .route import ReferenceRoute, RouteTracker
from .terrain import DepthCloud, ElevationMap
from .localization import GLIMLocalizer, LidarScanner, LidarScanner3D
from .minimap import render as render_map
from .mission import MissionController, RuleScoring
from .perception import (
    CAMERA_FOV_X, CAMERA_FOV_Y, CAMERA_HEIGHT, CAMERA_OFFSET, CAMERA_WIDTH,
    PERCEPTION_HZ, PerceptionWorld,
)
from .planning import OccupancyGrid, PathFollower
from .robot import SdogPolicy, quat_to_yaw

MJB = ASSETS / "scene.mjb"
MJB_GZ = ASSETS / "scene.mjb.gz"
POSE_MAGIC = 0x52424F50  # "RBOP"

MODES = {
    "logistics": {
        "label": "物资归位 · 决策树",
        "short": "任务赛",
        "description": "8 个物资箱从存放区搬运至对应归位区，最多携带 2 箱，优先同类叠放。",
        "spawn": START_LOGISTICS,
    },
    "obstacle": {
        "label": "障碍赛 · 参考轨迹跟踪",
        "short": "障碍赛",
        "description": "人工给定参考轨迹，机器人用 GLIM 定位跟踪，并按高程图在障碍前降速；使用粗糙地形策略。",
        "spawn": START_OBSTACLE,
    },
    "manual": {
        "label": "手动驾驶 · 自由探索",
        "short": "手动",
        "description": "W/S 前后、A/D 横移、Q/E 转向，Shift 加速，空格停车。",
        "spawn": START_MANUAL,
    },
}


class Simulator(threading.Thread):
    # which HTML page the shared HTTP layer serves at "/"
    PAGE = "index.html"

    def __init__(self, state: SimState, args):
        super().__init__(name="robocon-sim", daemon=True)
        self.state = state
        self.args = args
        self.mode = "logistics"
        self.started = False
        self.auto_start_at = None
        self.map_png = b""
        self.last_telemetry = 0.0
        self.last_scan = -1.0
        self.last_score = 0.0
        self.scan_clock = 0.0
        self._last_command = np.zeros(3, dtype=np.float32)
        self.last_reloc_attempt = -10.0
        self.lost_handled = False
        self._last_glim_pose: np.ndarray | None = None
        self._glim_anchor: np.ndarray | None = None
        self.glim_path: deque = deque(maxlen=600)
        self._glim_guard_reason: str | None = None
        self._glim_localizer_delta: float | None = None
        self.robot_cargo_contacts: list[str] = []
        self._robot_cargo_pairs_seen: set[str] = set()
        self.robot_cargo_contact_events = 0
        self.distance = 0.0
        self.last_gt = None
        self.gt_history: deque = deque(maxlen=600)
        self.wall_start = time.monotonic()
        self.elevation: ElevationMap | None = None
        self.depth_cloud: DepthCloud | None = None
        self.route: ReferenceRoute | None = None
        self.tracker: RouteTracker | None = None
        self.policies: dict = {}
        self.lidars3d: dict = {}
        self.terrain_guard = {"rise": 0.0, "drop": 0.0, "gradient": 0.0, "known": 0.0,
                              "blocked": False, "scale": 1.0}
        self._obstacle_stuck_since: float | None = None
        self._obstacle_last_xy: np.ndarray | None = None
        self._backoff_until = -1.0
        self._obstacle_stuck_strikes = 0
        self.obstacle_info: dict = {"progress": 0.0, "remain": 0.0, "cross_track": 0.0,
                                    "heading_error": 0.0, "done": False, "lookahead": [0, 0]}
        self.depth_clock = 0.0
        self.tick_durations: deque = deque(maxlen=400)
        self.tick_overruns = 0
        self.control_hz = 0.0
        self.last_rate_report = 0.0

    # ------------------------------------------------------------------ setup
    def load(self):
        if not SCENE.exists():
            scene_builder.build()
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        model = self.model
        model.opt.timestep = 0.002
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
        model.opt.iterations = 100
        if hasattr(model.opt, "ls_iterations"):
            model.opt.ls_iterations = 50
        self.data = mujoco.MjData(model)
        # One world, two policies: the mission keeps the flat checkpoint, the
        # obstacle mode swaps in the rough-terrain checkpoint (same 47x5 blind
        # observation, same PD gains), so switching modes needs no reload.
        self.policies = {
            "logistics": SdogPolicy(model, self.data, POLICY),
            "manual": SdogPolicy(model, self.data, POLICY),
            "obstacle": SdogPolicy(model, self.data, POLICY_OBSTACLE),
        }
        self.robot = self.policies["logistics"]
        self.arms = ArmController(model, self.data)
        self.cargo = CargoManager(model, self.data)
        self.grid = OccupancyGrid(model, self.data)
        self.lidar = LidarScanner(model, self.data)
        # The rough course has almost no vertical structure; GLIM's preprocessor
        # collapses the default 4k-ray cloud to ~100 points, so the obstacle
        # policy is fed a denser spin.  Two scanners share the same model/data.
        self.lidars3d = {
            "logistics": LidarScanner3D(model, self.data, rays_per_scan=LIDAR3D_RAYS_PER_SCAN),
            "manual": LidarScanner3D(model, self.data, rays_per_scan=LIDAR3D_RAYS_PER_SCAN),
            "obstacle": LidarScanner3D(model, self.data, rays_per_scan=OBSTACLE_LIDAR_RAYS),
        }
        self.lidar3d = self.lidars3d["logistics"]
        self.elevation = ElevationMap(ELEVATION_RESOLUTION)
        self.depth_cloud = DepthCloud(model, self.data)
        # The obstacle route is authored in the dashboard; a file can still be
        # supplied on the command line for headless runs.
        route_arg = getattr(self.args, "route", None)
        self.route = None
        self.tracker = None
        if route_arg:
            self.route = ReferenceRoute.from_json(route_arg)
            self.tracker = RouteTracker(self.route)
        self.imu_accel_adr, self.imu_gyro_adr = self._sensor_addresses(model)
        self.scoring = RuleScoring()
        self.perception = PerceptionWorld(model, self.data, self.cargo)
        self.perception_clock = 0.0
        self.mission = MissionController(self.cargo, self.grid, self.scoring, START_LOGISTICS[:2])
        self.mission.arms = self.arms
        self.mission.perception = self.perception
        self.localizer = GLIMLocalizer(START_LOGISTICS[:2], 0.0)
        self._prepare_scene_binary()
        root = pathlib.Path(__file__).resolve().parents[1]
        glim_build_dir = pathlib.Path(
            os.environ.get("ROBOCON_GLIM_BUILD_DIR", root / "build/glim-conda-runtime")
        )
        if not glim_build_dir.is_absolute():
            glim_build_dir = root / glim_build_dir
        self.glim_bridge = GLIMBridge(
            glim_build_dir / "mujoco_glim_bridge",
            root / "slam3d/config",
            glim_build_dir,
        )
        self.glim_pose = None
        self.glim_stamp = None
        self.glim_alignment = None
        self.glim_generation = self.glim_bridge.generation
        self.imu_pending = []
        self.state.config = self._config()
        self.state.map_png = render_map(model, self.data)
        self.spawn = START_LOGISTICS
        self._reset_runtime(first=True)

    def _prepare_scene_binary(self):
        """Export the compiled model for the browser's MuJoCo WASM runtime."""
        try:
            if not MJB.exists() or MJB.stat().st_mtime < SCENE.stat().st_mtime:
                mujoco.mj_saveModel(self.model, str(MJB), None)
            scene_bytes = MJB.read_bytes()
            gz_path = MJB_GZ
            if not gz_path.exists() or gz_path.stat().st_mtime < MJB.stat().st_mtime:
                gz_path.write_bytes(gzip.compress(scene_bytes, compresslevel=6))
            self.state.scene_bytes = scene_bytes
            self.state.scene_gzip = gz_path.read_bytes()
            self.state.scene_version = int(MJB.stat().st_mtime)
            print(
                f"[sim] browser scene: {MJB.name} {len(scene_bytes)/1e6:.1f} MB "
                f"({len(self.state.scene_gzip)/1e6:.1f} MB gzip)",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[sim] scene export failed: {type(exc).__name__}: {exc}", flush=True)
            self.state.scene_bytes = b""
            self.state.scene_gzip = b""

    def _config(self):
        return {
            "categories": [{"id": c, "zh": CATEGORY_ZH[c], "color": CATEGORY_COLORS[c]} for c in CATEGORIES],
            "storage": [{"x": cargo.initial[0], "y": cargo.initial[1], "category": cargo.category}
                        for cargo in self.cargo.cargo],
            "storage_slots": [{"x": x, "y": y} for x, y, _ in STORAGE],
            "home": {c: list(HOME[c]) for c in HOME_ORDER},
            "tree": TREE,
            "modes": {k: {"label": v["label"], "short": v["short"], "description": v["description"]} for k, v in MODES.items()},
            "camera": CAMERA_PRESETS,
            "bounds": [-7.35, 14.35, -3.15, 3.15],
            "mission_seconds": MISSION_SECONDS,
            "policy": "sdog_supermimic_flat.onnx · 47 obs · 5-frame history",
            "lidar3d": {
                "profile": LIDAR3D_PROFILE,
                "channels": LIDAR3D_CHANNELS,
                "scan_hz": LIDAR3D_SCAN_HZ,
                "rays_per_scan": LIDAR3D_RAYS_PER_SCAN,
                "max_range_m": LIDAR3D_MAX_RANGE,
                "noise_std_m": LIDAR3D_NOISE_STD,
                "imu_hz": 500.0,
                "hardware_target_point_rate_hz": 200000.0,
            },
            "obstacle": {
                "route": self.route.to_dict() if self.route else None,
                "policy": POLICY_OBSTACLE.name,
                "policy_note": "S-Dog SuperMimic rough, 47 obs x 5 history, blind",
                "elevation": {"resolution": ELEVATION_RESOLUTION, "cols": 160, "rows": 64},
                "spawn": list(START_OBSTACLE),
            },
            "map_url": "/map.png",
            "scene_url": "/scene.mjb",
            "scene_version": self.state.scene_version,
            "renderer": "mujoco-wasm+three",
            "nq": int(self.model.nq),
            "nmocap": int(self.model.nmocap),
            "cargo": {"mass_kg": CARGO_MASS, "size_m": 2 * CARGO_HALF_SIZE, "rule": "2027 V2.0 §3.2"},
            "perception": {
                "sensor": "depth-raycast",
                "hz": PERCEPTION_HZ,
                "mount_m": list(CAMERA_OFFSET),
                "model": "Intel RealSense D435i (depth stream)",
                "fov_deg": [round(math.degrees(CAMERA_FOV_X), 1), round(math.degrees(CAMERA_FOV_Y), 1)],
                "resolution": [CAMERA_WIDTH, CAMERA_HEIGHT],
                "control_source": "box world model; data.xpos is never used for arm targeting",
            },
            "arms": {
                "count": 2,
                "joints_per_arm": 4,
                "actuators": 8,
                "upper_m": ARM_LINK_UPPER,
                "fore_m": ARM_LINK_FORE,
                "cup_offset_m": ARM_CUP_OFFSET,
                "carry_box_local_m": list(ARM_CARRY_BOX),
                "effector": "vacuum-cup",
            },
        }

    def _reset_runtime(self, first=False):
        self.state.reset_id = (self.state.reset_id + 1) & 0xFFFFFFFF
        spawn = self.spawn
        self.robot.reset(spawn, 0.0)
        for _ in range(30):
            mujoco.mj_step(self.model, self.data)
        self.cargo.reset()
        self.perception.reset()
        self.perception_clock = 0.0
        with self.state.lock:
            self.state.depth_jpeg = b""
        self.robot = self.policies.get(self.mode, self.policies["logistics"])
        self.lidar3d = self.lidars3d.get(self.mode, self.lidars3d["logistics"])
        pos, quat, _ = self.robot.pose()
        self.arms.reset(pos, quat)
        for side in (1, -1):
            self.arms.stow(side)
        self.localizer.reset(spawn[:2], 0.0)
        self.mission.reset(spawn[:2])
        self.mission.arms = self.arms
        self.mission.perception = self.perception
        self.scoring.reset()
        self.started = False
        self.distance = 0.0
        self.last_gt = None
        self.gt_history.clear()
        self.last_scan = -1.0
        self.lidar3d.reset()
        self.imu_pending.clear()
        self.glim_pose = None
        self.glim_stamp = None
        self.glim_alignment = None
        self._last_glim_pose = None
        self._glim_anchor = None
        self.glim_path.clear()
        self._glim_guard_reason = None
        self._glim_localizer_delta = None
        self.robot_cargo_contacts = []
        self._robot_cargo_pairs_seen = set()
        self.robot_cargo_contact_events = 0
        if not first and hasattr(self, "glim_bridge"):
            self.glim_generation = self.glim_bridge.reset()
        self.scan_clock = 0.0
        self._last_command = np.zeros(3, dtype=np.float32)
        self.last_reloc_attempt = -10.0
        self.last_score = 0.0
        if self.mode == "obstacle":
            if self.tracker is not None:
                self.tracker.reset()
            self.elevation.reset()
            self.terrain_guard = {"rise": 0.0, "drop": 0.0, "gradient": 0.0, "known": 0.0,
                                  "blocked": False, "scale": 1.0}
            self._obstacle_stuck_since = None
            self._obstacle_last_xy = None
            self._backoff_until = -1.0
            self._obstacle_stuck_strikes = 0
            self.obstacle_info = {"progress": 0.0,
                                  "remain": round(self.route.length, 3) if self.route else 0.0,
                                  "cross_track": 0.0, "heading_error": 0.0,
                                  "done": False, "lookahead": [0.0, 0.0]}
        self.depth_clock = 0.0
        self.auto_start_at = None
        with self.state.lock:
            self.state.error = None
        self._publish_pose()

    @staticmethod
    def _sensor_addresses(model):
        acc_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_accel")
        gyro_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
        if acc_id < 0 or gyro_id < 0:
            raise ValueError("MuJoCo scene must define imu_accel and imu_gyro sensors")
        return int(model.sensor_adr[acc_id]), int(model.sensor_adr[gyro_id])

    def _capture_slam_sensors(self):
        stamp = float(self.data.time)
        accel = self.data.sensordata[self.imu_accel_adr:self.imu_accel_adr + 3].copy()
        gyro = self.data.sensordata[self.imu_gyro_adr:self.imu_gyro_adr + 3].copy()
        self.imu_pending.append((stamp, accel, gyro))
        scan = self.lidar3d.capture_step(stamp)
        if scan is not None:
            if self.mode == "obstacle" and self.elevation is not None:
                self._integrate_scan(scan)
            if self.glim_bridge.submit(self.imu_pending, scan):
                self.imu_pending = []

    def _integrate_scan(self, scan):
        _, points, _ = scan
        if len(points) == 0:
            return
        site = self.lidar3d.site_id
        pos = self.data.site_xpos[site].copy()
        rot = self.data.site_xmat[site].reshape(3, 3)
        world = points[:, :3] @ rot.T + pos
        base = self.data.qpos[self.robot.qpos_adr:self.robot.qpos_adr + 2]
        self.elevation.integrate(world, base_xy=base, min_range=0.32)

    def _terrain_speed(self, pose) -> float:
        """Slow down when the reference line leaves the traversable envelope."""
        if self.route is None or self.tracker is None:
            return 1.0
        look = self.route.point_at(min(self.route.length, self.tracker.s + 0.9))
        base_h = self.elevation.height_at(float(pose[0]), float(pose[1]), unknown=0.0)
        report = self.elevation.step_report((float(pose[0]), float(pose[1])), look, base_h)
        scale = 1.0
        if report["known"] < 0.25:
            scale = 0.75
        if report["rise"] > 0.18:
            scale = 0.5
        # Only a real step (steep local gradient) stops the robot; ramps and
        # the obstacle-course climbs are slowed, not refused.
        if report["blocked"]:
            scale = 0.0
        if report["drop"] > 0.40:
            scale = min(scale, 0.55)
        report["scale"] = scale
        self.terrain_guard = report
        return scale

    def _publish_pose(self):
        """Publish a compact binary pose packet for the WASM/Three.js viewer.

        Layout: uint32 magic, uint32 sequence, uint32 reset id, float64 sim
        time, then float32 qpos, mocap positions and mocap quaternions.  The
        browser runs MuJoCo forward kinematics on these values, so only ~0.5 kB
        per frame crosses the wire instead of a rendered image.
        """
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

    def _switch_mode(self, mode: str):
        if mode not in MODES:
            return
        self.mode = mode
        self.spawn = MODES[mode]["spawn"]
        self._reset_runtime()
        with self.state.lock:
            self.state.paused = False

    # ------------------------------------------------------------------- loop
    def run(self):
        try:
            if not hasattr(self, "model"):
                self.load()
        except Exception as exc:  # noqa: BLE001
            with self.state.lock:
                self.state.error = f"init: {type(exc).__name__}: {exc}"
            print(f"[sim] init failed: {type(exc).__name__}: {exc}", flush=True)
            return
        dt = 0.02
        next_tick = time.perf_counter()
        try:
            while not self.state.stop.is_set():
                now = time.perf_counter()
                if self.state.layout_requested is not None:
                    with self.state.lock:
                        layout = self.state.layout_requested
                        self.state.layout_requested = None
                    self.cargo.set_layout(layout)
                    self.perception.reset()
                    self.perception_clock = 0.0
                    self.state.config = self._config()
                    self.state.map_png = render_map(self.model, self.data)
                    with self.state.lock:
                        self.state.layout_confirmed = True
                        self.state.layout_applied.set()
                    self._publish_pose()
                if self.state.reset_requested:
                    with self.state.lock:
                        self.state.reset_requested = False
                    self._reset_runtime()
                if self.state.pending_mode is not None:
                    mode = self.state.pending_mode
                    with self.state.lock:
                        self.state.pending_mode = None
                    self._switch_mode(mode)
                if self.state.paused:
                    time.sleep(0.02)
                    next_tick = time.perf_counter()
                    continue
                if now < next_tick:
                    time.sleep(min(next_tick - now, 0.004))
                    continue
                if now - next_tick > 0.12:
                    next_tick = now
                tick_started = time.perf_counter()
                self._tick(dt)
                tick_elapsed = time.perf_counter() - tick_started
                self.tick_durations.append(tick_elapsed)
                if tick_elapsed > dt:
                    self.tick_overruns += 1
                if len(self.tick_durations) >= 50:
                    self.control_hz = 1.0 / (sum(self.tick_durations) / len(self.tick_durations))
                next_tick += dt
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            with self.state.lock:
                self.state.error = f"runtime: {type(exc).__name__}: {exc}"
        finally:
            self.state.stop.set()
            if hasattr(self, "glim_bridge"):
                self.glim_bridge.close()

    def _record_robot_cargo_contacts(self) -> None:
        """Track foot/body contact with cargo for home-zone clearance tuning."""
        hits = []
        for contact in self.data.contact[:self.data.ncon]:
            g1, g2 = int(contact.geom1), int(contact.geom2)
            n1 = self.model.geom(g1).name or ""
            n2 = self.model.geom(g2).name or ""
            if n1.startswith("block_") and not n2.startswith(("arm_", "block_")):
                body = self.model.body(int(self.model.geom_bodyid[g2])).name or ""
            elif n2.startswith("block_") and not n1.startswith(("arm_", "block_")):
                body = self.model.body(int(self.model.geom_bodyid[g1])).name or ""
            else:
                continue
            if not body.startswith(("FL_", "FR_", "RL_", "RR_", "base_link")):
                continue
            pair = f"{body}->{n1 if n1.startswith('block_') else n2}"
            hits.append(pair)
            if pair not in self._robot_cargo_pairs_seen:
                self._robot_cargo_pairs_seen.add(pair)
                self.robot_cargo_contact_events += 1
                self.mission.log(f"机身/足端接触箱体: {pair}", "warn")
        self.robot_cargo_contacts = hits

    def _glim_guard(self) -> bool:
        """Reject a locally consistent but globally wrong GLIM pose.

        Navigation is 3-D only: a pose outside the field, or a single-update
        jump larger than the robot can physically travel, means GLIM has
        re-anchored to a wrong place and the controller must stop.

        The legacy 2-D range-inertial localizer is **not** used as a veto any
        more.  It runs against a self-built submap of a long, feature-poor
        arena (cargo boxes are invisible to it by design), so its along-wall
        translation is unobservable and it drifts by metres while still
        reporting TRACKING.  Comparing it with GLIM therefore produced alarms
        that said "GLIM/2D inconsistent" when GLIM was centimetre-accurate.
        Its distance is still published for diagnostics only.
        """
        if self.glim_pose is None:
            return False
        x, y = float(self.glim_pose[0]), float(self.glim_pose[1])
        if not (-7.35 <= x <= 14.35 and -3.15 <= y <= 3.15):
            self._glim_guard_reason = f"GLIM 越界 ({x:.2f},{y:.2f})"
            return False
        jump = None
        if self._last_glim_pose is not None:
            jump = float(np.linalg.norm(self.glim_pose[:2] - self._last_glim_pose[:2]))
            if jump > 0.9:
                self._glim_guard_reason = f"GLIM 位姿跳变 {jump:.2f} m"
                return False
        self._glim_localizer_delta = None
        if self.localizer.status in ("TRACKING", "DEGRADED") and self.localizer.inliers >= 20:
            # Diagnostic only: the 2-D estimate is a drifted shadow of GLIM.
            self._glim_localizer_delta = float(
                np.linalg.norm(self.glim_pose[:2] - self.localizer.pose[:2]))
        self._last_glim_pose = self.glim_pose.copy()
        self._glim_guard_reason = None
        return True

    def _tick(self, dt):
        st = self.state
        # Depth-camera box world model.  This runs before the mission task
        # selects/approaches a box, so control uses perceived centres rather
        # than the simulator's body pose.
        base_pos, base_quat, _ = self.robot.pose()
        self.perception_clock += dt
        if self.mode == "logistics" and self.perception_clock >= 1.0 / PERCEPTION_HZ - 1e-9:
            self.perception.update(base_pos, base_quat, float(self.data.time))
            self.perception_clock = 0.0
            panel = self.perception.panel_jpeg()
            with self.state.lock:
                self.state.depth_jpeg = panel
        # A native GLIM restart gets a new generation.  Drop the stale pose and
        # re-anchor the next estimate to the last accepted 3-D pose instead of
        # jumping the robot back to the spawn point (or onto the drifted 2-D
        # localizer).
        if self.glim_bridge.generation != self.glim_generation:
            self.glim_generation = self.glim_bridge.generation
            self.glim_pose = None
            self.glim_stamp = None
            self.glim_alignment = None
            self._last_glim_pose = None
            self._glim_guard_reason = None
        if st.relocalize_requested:
            self._last_glim_pose = None
            self._glim_guard_reason = None
        glim_age = math.inf if self.glim_stamp is None else max(0.0, float(self.data.time) - self.glim_stamp)
        glim_guard_ok = self._glim_guard()
        glim_valid = (
            self.glim_pose is not None and glim_age <= 0.75 and glim_guard_ok
        )
        navigation_pose = self.glim_pose if glim_valid else self.localizer.pose
        if glim_valid:
            # Remove the estimator-to-control latency by dead-reckoning the
            # delayed pose over a bounded age (max 0.30 s).
            age = min(max(0.0, float(self.data.time) - self.glim_stamp), 0.30)
            if age > 0.0:
                vx, vy = self.robot.world_velocity()[:2]
                yaw = self.glim_pose[2] + self.robot.yaw_rate_world() * age
                navigation_pose = np.array([
                    self.glim_pose[0] + vx * age,
                    self.glim_pose[1] + vy * age,
                    (yaw + math.pi) % (2.0 * math.pi) - math.pi,
                ])
        if self.mode == "manual":
            cmd = self._manual_command()
        elif not glim_valid:
            cmd = np.zeros(3, dtype=np.float32)
            self.obstacle_info["done"] = self.tracker.done if self.tracker else False
        elif self.mode == "obstacle":
            now = float(self.data.time)
            pos_xy = np.array([self.data.qpos[self.robot.qpos_adr],
                               self.data.qpos[self.robot.qpos_adr + 1]])
            if now < self._backoff_until:
                cmd = np.array([-0.30, 0.0, 0.0], dtype=np.float32)
            elif self.tracker is None:
                cmd = np.zeros(3, dtype=np.float32)
            elif self.started:
                scale = self._terrain_speed(navigation_pose)
                cmd, self.obstacle_info = self.tracker.command(navigation_pose, speed_scale=scale)
            else:
                _, self.obstacle_info = self.tracker.command(navigation_pose, speed_scale=0.0)
                self.obstacle_info["done"] = self.tracker.done
                cmd = np.zeros(3, dtype=np.float32)
            if (self.started and now >= self._backoff_until
                    and not (self.tracker is not None and self.tracker.done)):
                if (self._obstacle_last_xy is None
                        or float(np.linalg.norm(pos_xy - self._obstacle_last_xy)) > 0.05):
                    self._obstacle_last_xy = pos_xy
                    self._obstacle_stuck_since = None
                elif self._obstacle_stuck_since is None:
                    self._obstacle_stuck_since = now
                elif now - self._obstacle_stuck_since > 3.0:
                    self._obstacle_stuck_since = None
                    self._obstacle_last_xy = None
                    self._obstacle_stuck_strikes += 1
                    if self._obstacle_stuck_strikes == 1:
                        self._backoff_until = now + 0.6
                        self.mission.log("前进受阻 · 后退重试", "warn")
                        cmd = np.array([-0.30, 0.0, 0.0], dtype=np.float32)
                    else:
                        self.started = False
                        self.mission.log("前方地形无法通过 · 已停止跟踪，请重新绘制轨迹", "warn")
                        cmd = np.zeros(3, dtype=np.float32)
        else:
            cmd = self.mission.step(navigation_pose, self.robot, dt) if self.started else np.zeros(3, dtype=np.float32)
        cmd = np.asarray(cmd, dtype=np.float32)
        self._last_command = cmd.copy()
        cmd[0] = float(np.clip(cmd[0], -CMD_LIMITS[0], CMD_LIMITS[0]))
        cmd[1] = float(np.clip(cmd[1], -CMD_LIMITS[1], CMD_LIMITS[1]))
        cmd[2] = float(np.clip(cmd[2], -CMD_LIMITS[2], CMD_LIMITS[2]))
        # 机械臂用控制步时钟推进（50 Hz）；位置执行器在每个物理子步内保持目标。
        base_pos, base_quat, _ = self.robot.pose()
        self.arms.step(dt, base_pos, base_quat)

        self.robot.infer_step(cmd, post_step=self._capture_slam_sensors)
        if self.mode == "obstacle" and self.elevation is not None:
            self.depth_clock += dt
            if self.depth_clock >= 0.1:
                self.depth_clock = 0.0
                cloud = self.depth_cloud.scan(base_pos, base_quat)
                base = self.data.qpos[self.robot.qpos_adr:self.robot.qpos_adr + 2]
                self.elevation.integrate(cloud, base_xy=base, min_range=0.28)
        if self.mode == "logistics":
            self._record_robot_cargo_contacts()
        for record in self.glim_bridge.drain_poses():
            if record.get("generation") != self.glim_generation:
                continue
            raw = np.asarray(record["pose"], dtype=np.float64)
            self.glim_stamp = float(record["stamp"])
            yaw_est = math.atan2(
                2.0 * (raw[6] * raw[5] + raw[3] * raw[4]),
                1.0 - 2.0 * (raw[4] ** 2 + raw[5] ** 2),
            )
            if self.glim_alignment is None:
                angle = -yaw_est
                c, s = math.cos(angle), math.sin(angle)
                aligned_xy = np.array([c * raw[0] - s * raw[1], s * raw[0] + c * raw[1]])
                # The first pose is anchored to the spawn.  A restarted
                # estimator is anchored to the last accepted 3-D pose, never to
                # the drifting 2-D localizer; the latter is only a last resort.
                if self._glim_anchor is not None:
                    anchor = self._glim_anchor[:2]
                else:
                    anchor = self.localizer.pose[:2]
                self.glim_alignment = (angle, anchor[0] - aligned_xy[0], anchor[1] - aligned_xy[1])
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
                                  self.glim_pose[1] - self.glim_path[-1][1]) > 0.12):
                self.glim_path.append((float(self.glim_pose[0]), float(self.glim_pose[1])))
        pos, quat, yaw = self.robot.pose()
        gt = np.array([pos[0], pos[1], yaw], dtype=np.float64)
        self.gt_history.append((float(self.data.time), float(pos[0]), float(pos[1]), float(yaw)))
        # Suction/release is owned by the arm tasks; cargo is now a collision
        # body, not a proximity-triggered attachment.
        # Range-inertial localization.
        self.localizer.predict(dt, self.robot.body_velocity(), self.robot.yaw_rate_world())
        self.scan_clock += dt
        if self.scan_clock - self.last_scan >= 0.1 - 1e-9:
            scan = self.lidar.scan(pos, yaw)
            if st.relocalize_requested:
                st.relocalize_requested = False
                self.localizer.relocalize(scan)
            self.localizer.update(scan, gt)
            self.last_scan = self.scan_clock
        if self.last_gt is not None:
            self.distance += math.hypot(pos[0] - self.last_gt[0], pos[1] - self.last_gt[1])
        self.last_gt = (pos[0], pos[1])
        self._publish_pose()
        now = time.monotonic()
        if now - self.last_telemetry >= 0.10:
            self.last_telemetry = now
            self._publish_telemetry()

    def _manual_command(self):
        keys = set(self.state.keys)
        turbo = 1.6 if "shift" in keys else 1.0
        if "space" in keys:
            return np.zeros(3, dtype=np.float32)
        return np.array([
            (int("w" in keys) - int("s" in keys)) * 0.85 * turbo,
            (int("a" in keys) - int("d" in keys)) * 0.45 * turbo,
            (int("q" in keys) - int("e" in keys)) * 1.0 * turbo,
        ], dtype=np.float32)

    def _gt_at(self, stamp: float):
        """Interpolate ground truth at a delayed pose timestamp."""
        if stamp is None or len(self.gt_history) < 2:
            return None
        hist = self.gt_history
        if stamp <= hist[0][0]:
            return hist[0][1], hist[0][2], hist[0][3]
        if stamp >= hist[-1][0]:
            return hist[-1][1], hist[-1][2], hist[-1][3]
        for (t0, x0, y0, w0), (t1, x1, y1, w1) in zip(hist, list(hist)[1:]):
            if t0 <= stamp <= t1:
                a = (stamp - t0) / max(1e-6, t1 - t0)
                dw = (w1 - w0 + math.pi) % (2.0 * math.pi) - math.pi
                return x0 + (x1 - x0) * a, y0 + (y1 - y0) * a, w0 + dw * a
        return None

    def _publish_telemetry(self):
        st = self.state
        pos, quat, yaw = self.robot.pose()
        gt = np.array([pos[0], pos[1], yaw], dtype=np.float64)
        glim_valid = self.glim_pose is not None and max(0.0, float(self.data.time) - self.glim_stamp) <= 0.75
        estimate_pose = self.glim_pose if glim_valid else self.localizer.pose
        scan = self.localizer.last_scan
        aligned = self._gt_at(self.glim_stamp) if self.glim_stamp is not None else None
        step = max(1, len(scan) // 140)
        scan_small = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in scan[::step]]
        score = self.scoring.evaluate(self.cargo)
        mission_t = self.mission.telemetry()
        if self.mode == "obstacle":
            info = self.obstacle_info
            mission_t = {
                "started": self.started,
                "finished": bool(info.get("done")),
                "time": round(float(self.data.time), 2),
                "time_left": round(max(0.0, MISSION_SECONDS - float(self.data.time)), 1),
                "decision_path": ["root", "obstacle", "route"],
                "node_states": {"obstacle": "active", "route": "active"},
                "reason": "跟踪参考轨迹 · 地形守卫限速",
                "action": "route",
                "status": "轨迹完成" if info.get("done") else ("跟踪中" if self.started else "待机"),
                "task": {
                    "kind": "route", "state": "done" if info.get("done") else ("run" if self.started else "idle"),
                    "note": f"剩余 {info.get('remain', 0.0):.1f} m", "target": None,
                    "elapsed": 0.0, "timeout": 0.0,
                },
                "logs": [], "bar_crossed": False, "carried": 0, "carry_limit": 2,
            }
            score = {"total": 0, "bar": 0, "items": [], "max": 0, "battle": 0}
        path = []
        target = None
        task = None
        if self.mode == "logistics" and self.mission.task is not None:
            task = mission_t.get("task")
            follower = getattr(self.mission.task, "follower", None)
            if follower is not None and follower.plan is not None:
                path = [[round(x, 2), round(y, 2)] for x, y in follower.plan.points[::2]]
                if follower.plan.points:
                    target = list(follower.plan.points[-1])
        elif self.mode == "obstacle" and self.route is not None:
            task = mission_t.get("task")
            path = [[round(float(x), 2), round(float(y), 2)] for x, y in self.route.points[::2]]
            target = list(self.obstacle_info.get("lookahead", [0.0, 0.0]))
        telemetry = {
            "ok": True,
            "server_time": time.time(),
            "mode": self.mode,
            "paused": st.paused,
            "started": self.started,
            "layout_confirmed": st.layout_confirmed,
            "sim_time": round(float(self.data.time), 2),
            "wall_time": round(time.monotonic() - self.wall_start, 1),
            "control_hz": round(float(self.control_hz), 1),
            "control_overruns": int(self.tick_overruns),
            "error": st.error,
            "renderer": "mujoco-wasm+three",
            "robot": {
                "gt": [round(float(gt[0]), 3), round(float(gt[1]), 3), round(float((gt[2] + math.pi) % (2 * math.pi) - math.pi), 3)],
                "est": [round(float(estimate_pose[0]), 3), round(float(estimate_pose[1]), 3), round(float((estimate_pose[2] + math.pi) % (2 * math.pi) - math.pi), 3)],
                "z": round(float(pos[2]), 3),
                "tilt": round(self.robot.tilt(), 1),
                "fallen": self.robot.fallen(),
                "velocity": [round(float(v), 2) for v in self.robot.body_velocity()[:2]],
                "command": [round(float(v), 2) for v in self._last_command] if hasattr(self, "_last_command") else [0, 0, 0],
                "yaw_rate": round(self.robot.yaw_rate(), 2),
            },
            "loc": {
                "status": self.localizer.status,
                "inliers": int(self.localizer.inliers),
                "rmse": round(float(self.localizer.rmse), 4),
                "correction": round(float(self.localizer.correction), 3),
                "latency_ms": round(float(self.localizer.latency_ms), 2),
                "error": round(float(math.hypot(self.localizer.pose[0] - gt[0], self.localizer.pose[1] - gt[1])), 4),
                "yaw_error": round(float(abs((self.localizer.pose[2] - gt[2] + math.pi) % (2 * math.pi) - math.pi)), 4),
                "keyframes": len(self.localizer.mapper.poses),
                "loop_closures": self.localizer.mapper.loop_closures,
                "mapped_points": sum(len(scan) for scan in self.localizer.mapper.scans),
                "scan": scan_small,
                "trajectory": [[round(float(x), 2), round(float(y), 2)] for x, y in self.localizer.trajectory[-240:]],
                "glim_trajectory": [[round(float(x), 2), round(float(y), 2)] for x, y in list(self.glim_path)[-240:]],
                "glim_status": self.glim_bridge.status(),
                "glim_pose": None if self.glim_pose is None else [round(float(v), 4) for v in self.glim_pose],
                "glim_stamp": self.glim_stamp,
                "glim_valid": glim_valid,
                "control_source": "manual" if self.mode == "manual" else "glim" if glim_valid else "stopped",
                "glim_latency_ms": None if self.glim_stamp is None else round(max(0.0, self.data.time - self.glim_stamp) * 1000.0, 1),
                "glim_error": None if self.glim_pose is None or aligned is None else round(float(math.hypot(self.glim_pose[0] - aligned[0], self.glim_pose[1] - aligned[1])), 4),
                "glim_yaw_error": None if self.glim_pose is None or aligned is None else round(float(abs((self.glim_pose[2] - aligned[2] + math.pi) % (2 * math.pi) - math.pi)), 4),
                "glim_error_live": None if self.glim_pose is None else round(float(math.hypot(self.glim_pose[0] - gt[0], self.glim_pose[1] - gt[1])), 4),
                "glim_yaw_error_live": None if self.glim_pose is None else round(float(abs((self.glim_pose[2] - gt[2] + math.pi) % (2 * math.pi) - math.pi)), 4),
                "glim_aligned": aligned is not None,
                "guard": self._glim_guard_reason,
                "glim_localizer_delta": None if self._glim_localizer_delta is None else round(float(self._glim_localizer_delta), 3),
            },
            "obstacle": {
                "route": None if self.route is None else {
                    "name": self.route.name,
                    "progress": round(float(self.obstacle_info.get("progress", 0.0)), 3),
                    "remain": round(float(self.obstacle_info.get("remain", 0.0)), 3),
                    "total": round(self.route.length, 2),
                    "cross_track": round(float(self.obstacle_info.get("cross_track", 0.0)), 3),
                    "heading_error": round(float(self.obstacle_info.get("heading_error", 0.0)), 2),
                    "lookahead": [round(float(v), 3) for v in self.obstacle_info.get("lookahead", (0.0, 0.0))],
                    "done": bool(self.obstacle_info.get("done", False)),
                    "points": [[round(float(x), 2), round(float(y), 2)] for x, y in self.route.points[::2]],
                },
                "terrain": {
                    "resolution": ELEVATION_RESOLUTION,
                    "known_ratio": round(float(np.mean(self.elevation.hits > 0)), 3),
                    "rise": round(float(self.terrain_guard.get("rise", 0.0)), 3),
                    "drop": round(float(self.terrain_guard.get("drop", 0.0)), 3),
                    "gradient": round(float(self.terrain_guard.get("gradient", 0.0)), 2),
                    "blocked": bool(self.terrain_guard.get("blocked", False)),
                    "speed_scale": round(float(self.terrain_guard.get("scale", 1.0)), 2),
                    "grid": np.asarray(self.elevation.downsampled(160, 64), dtype=float).T.tolist(),
                    "rows": 64, "cols": 160,
                },
                "policy": POLICY_OBSTACLE.name,
            },
            "cargo": self.cargo.snapshot(),
            "arms": [
                {
                    "side": arm.side,
                    "mode": arm.mode,
                    "cup": [round(float(v), 3) for v in self.arms.cup_world(arm.side)],
                    "joints": [round(float(v), 3) for v in self.arms.joints(arm.side)],
                    "reached": bool(self.arms.is_reached(arm.side, 0.08)),
                }
                for arm in self.arms.arms.values()
            ],
            "decision": mission_t,
            "score": score,
            "path": path,
            "target": target,
            "task": task,
            "stats": {
                "distance": round(self.distance, 2),
                "robot_cargo_contacts": self.robot_cargo_contacts,
                "robot_cargo_contact_events": self.robot_cargo_contact_events,
                "carried": self.cargo.carried_count,
                "delivered": sum(1 for c in self.cargo.cargo if c.deposited_zone),
            },
            "camera": {"mode": st.camera_mode},
            "perception": {
                "hz": PERCEPTION_HZ,
                "age": None if self.perception.last_scan_time < 0 else round(max(0.0, float(self.data.time) - self.perception.last_scan_time), 3),
                "detections": self.perception.snapshot(),
            },
            "config": {"mission_seconds": MISSION_SECONDS},
        }
        with st.lock:
            st.telemetry = telemetry

    def _set_command_for_telemetry(self, cmd):
        self._last_command = cmd


    def _log_route(self, points):
        print(f"[sim] obstacle route drawn: {len(points)} waypoints", flush=True)

    # ------------------------------------------------------------- HTTP API
    def api_post(self, path, payload):
        """Mission-specific POST endpoints; camera/keys live in the web layer."""
        if path == "/api/mission":
            action = payload.get("action")
            with self.state.lock:
                if action == "start":
                    if self.started:
                        return {"ok": True, "already": True}, 200
                    if self.mode == "logistics" and not self.state.layout_confirmed:
                        return {"error": "请先确认物资布置"}, 409
                    if self.mode == "obstacle" and self.tracker is None:
                        return {"error": "请先在地图上绘制参考轨迹"}, 409
                    self.auto_start_at = None
                    self.started = True
                    self.state.paused = False
                    if self.mode == "logistics":
                        self.mission.start()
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
        if path == "/api/storage-layout":
            raw = payload.get("storage")
            if not isinstance(raw, list) or len(raw) != len(STORAGE):
                return {"error": "需要提供全部 8 个物块位置"}, 400
            positions = []
            try:
                entries = sorted(raw, key=lambda item: int(item["id"]))
                for index, item in enumerate(entries):
                    if int(item["id"]) != index:
                        raise ValueError("物块编号不完整")
                    x, y = float(item["x"]), float(item["y"])
                    if not (8.1 <= x <= 13.9 and -1.9 <= y <= 1.9):
                        raise ValueError("物块必须位于任务场地内")
                    positions.append((x, y))
                for i, (x, y) in enumerate(positions):
                    for ox, oy in positions[:i]:
                        if abs(x - ox) < 0.2 and abs(y - oy) < 0.2:
                            raise ValueError("物块之间不能重叠")
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                return {"error": str(exc) or "物块坐标无效"}, 400
            with self.state.lock:
                if self.started or self.mode != "logistics":
                    return {"error": "仅可在任务赛启动前编辑物资布置"}, 409
                self.state.layout_confirmed = False
                self.state.layout_applied.clear()
                self.state.layout_requested = positions
            if not self.state.layout_applied.wait(timeout=3.0):
                return {"error": "仿真未能应用物资布置"}, 503
            return {"ok": True}, 200
        if path == "/api/route":
            raw = payload.get("points")
            if not isinstance(raw, list) or not (2 <= len(raw) <= 600):
                return {"error": "轨迹至少需要 2 个点"}, 400
            points = []
            try:
                for item in raw:
                    x, y = float(item[0]), float(item[1])
                    if not (-7.2 <= x <= 7.6 and -3.1 <= y <= 3.1):
                        raise ValueError("轨迹点必须在障碍赛场地内")
                    points.append((x, y))
            except (TypeError, ValueError, IndexError) as exc:
                return {"error": str(exc) or "轨迹点无效"}, 400
            cruise = float(payload.get("cruise", 0.5))
            cruise = max(0.15, min(0.9, cruise))
            with self.state.lock:
                self.route = ReferenceRoute.from_waypoints(points, cruise=cruise,
                                                           step=0.12, name="drawn")
                self.tracker = RouteTracker(self.route)
                self.tracker.reset()
                self.obstacle_info = {"progress": 0.0, "remain": round(self.route.length, 3),
                                      "cross_track": 0.0, "heading_error": 0.0,
                                      "done": False, "lookahead": [0.0, 0.0]}
                self.terrain_guard = {"rise": 0.0, "drop": 0.0, "known": 0.0,
                                      "blocked": False, "scale": 1.0}
                self.started = False
                self.state.config.setdefault("obstacle", {})["route"] = self.route.to_dict()
            self._log_route(points)
            return {"ok": True, "route": self.route.to_dict()}, 200
        if path == "/api/mode":
            mode = payload.get("mode")
            if mode not in MODES:
                return {"error": "unknown mode"}, 400
            with self.state.lock:
                self.state.pending_mode = mode
                self.state.paused = False
            return {"ok": True}, 200
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--no-autostart", action="store_true")
    parser.add_argument("--route", default=None, help="reference route JSON for obstacle mode")
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    sources = (
        scene_builder.FIELD,
        scene_builder.ROBOT,
        pathlib.Path(scene_builder.__file__),
        pathlib.Path(__file__).with_name("config.py"),
    )
    if not SCENE.exists() or SCENE.stat().st_mtime < max(p.stat().st_mtime for p in sources):
        scene_builder.build()
    state = SimState()
    sim = Simulator(state, args)
    sim.load()
    state.config = sim.state.config
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    httpd.state = state
    httpd.sim = sim
    sim.start()
    url = f"http://{args.host}:{args.port}/"
    print(f"[sim] ROBOCON 2027 simulator ready: {url}", flush=True)
    print(f"[sim] policy: {POLICY}", flush=True)
    if not (WEB / "vendor/mujoco/mujoco.wasm").is_file():
        print(
            "[sim] warning: browser vendor assets are missing; "
            "run ./scripts/vendor_web_assets.sh",
            flush=True,
        )
    if not args.no_open:
        try:
            import webbrowser
            webbrowser.open(url)
        except Exception:
            pass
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

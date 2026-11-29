"""Record the full ROBOCON logistics mission from an offscreen 1080p camera.

The simulator renders in the browser by default; this script drives the same
server-side MuJoCo loop with an EGL offscreen renderer so the whole transport
run can be captured as a video without a browser.

Capture and control use separate clocks: the control thread only copies the
current ``qpos`` into a slot, while a render thread owns its own model/data and
encodes frames at a fixed rate.  Rendering therefore cannot slow the 50 Hz
control loop down.

Run with the project environment and an OpenGL backend:
    MUJOCO_GL=egl ./scripts/with_project_env.sh python scripts/record_mission.py \
        --out build/recordings/mission_1080p.mp4
"""
from __future__ import annotations

import argparse
import pathlib
import queue
import subprocess
import sys
import threading
import time
import types

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _render_worker(scene_path: str, out: str, width: int, height: int, fps: float,
                   distance: float, elevation: float, azimuth: float, frames) -> None:
    """独立进程渲染/编码：与控制线程不共享 GIL，不影响 50 Hz 控制节拍。"""
    import imageio_ffmpeg
    import mujoco

    encoder = subprocess.Popen(
        [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", f"{fps}", "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", out,
        ],
        stdin=subprocess.PIPE,
    )
    model = mujoco.MjModel.from_xml_path(scene_path)
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = model.body("base_link").id
    camera.distance = distance
    camera.elevation = elevation
    camera.azimuth = azimuth
    renderer = mujoco.Renderer(model, height, width)
    try:
        while True:
            qpos = frames.get()
            if qpos is None:
                break
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            frame = renderer.render()
            encoder.stdin.write(np.ascontiguousarray(frame).tobytes())
    finally:
        renderer.close()
        encoder.stdin.close()
        encoder.wait(timeout=300)


class FrameRecorder:
    """独立渲染进程的父端：只把 qpos 快照放进队列。"""

    def __init__(self, scene_path: pathlib.Path, out: pathlib.Path, width: int, height: int,
                 fps: float, distance: float, elevation: float, azimuth: float):
        import multiprocessing

        self.fps = fps
        self.stride = max(1, round(50.0 / fps))
        self.out = out
        self.dropped = 0
        self.written = 0
        out.parent.mkdir(parents=True, exist_ok=True)
        context = multiprocessing.get_context("spawn")
        self.frames = context.Queue(maxsize=2)
        self.process = context.Process(
            target=_render_worker,
            args=(str(scene_path), str(out), width, height, fps, distance, elevation, azimuth, self.frames),
            daemon=False,
        )
        self.process.start()

    def push(self, qpos: np.ndarray, tick: int) -> None:
        if tick % self.stride:
            return
        snapshot = np.array(qpos, dtype=np.float64, copy=True)
        try:
            self.frames.put_nowait(snapshot)
            self.written += 1
        except Exception:  # queue.Full
            self.dropped += 1

    def close(self) -> None:
        self.frames.put(None)
        self.process.join(timeout=600)
        if self.process.exitcode != 0:
            raise RuntimeError(f"render process exited with code {self.process.exitcode}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "build/recordings/mission_1080p.mp4"))
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=float, default=50.0)
    parser.add_argument("--mission-seconds", type=float, default=180.0)
    parser.add_argument("--camera-distance", type=float, default=3.4)
    parser.add_argument("--camera-elevation", type=float, default=-18.0)
    parser.add_argument("--camera-azimuth", type=float, default=115.0)
    parser.add_argument("--dry-run", action="store_true", help="run the mission without writing video")
    args = parser.parse_args()

    from sim import app as simapp
    from sim.config import SCENE

    state = simapp.SimState()
    sim_args = types.SimpleNamespace(
        host="127.0.0.1", port=0, width=args.width, height=args.height,
        no_open=True, no_autostart=False,
    )
    sim = simapp.Simulator(state, sim_args)
    sim.load()
    print(f"[record] policy: {simapp.POLICY.name}", flush=True)

    recorder = None
    if not args.dry_run:
        recorder = FrameRecorder(SCENE, pathlib.Path(args.out), args.width, args.height, args.fps,
                                 args.camera_distance, args.camera_elevation, args.camera_azimuth)
        print(f"[record] writing {args.out} at {args.width}x{args.height}@{args.fps:g}", flush=True)

    original_tick = sim._tick

    tick_index = 0

    def tick(dt: float) -> None:
        nonlocal tick_index
        original_tick(dt)
        if recorder is not None:
            recorder.push(sim.data.qpos, tick_index)
        tick_index += 1

    sim._tick = tick
    sim.start()

    deadline = time.monotonic() + 30.0
    while sim.glim_pose is None and time.monotonic() < deadline and not state.stop.is_set():
        time.sleep(0.2)
    if sim.glim_pose is None:
        print("[record] GLIM pose unavailable; autonomous commands would stay zero", flush=True)
    sim.started = True
    sim.mission.start()
    print("[record] mission started", flush=True)

    printed: set[tuple[float, str]] = set()
    started_at = time.monotonic()
    while not state.stop.is_set():
        time.sleep(0.5)
        for entry in sim.mission.logs:
            key = (entry["t"], entry["text"])
            if key in printed:
                continue
            printed.add(key)
            print(f"[mission {entry['t']:6.1f}s] {entry['text']}", flush=True)
        if int(time.monotonic() - started_at) % 10 == 0 and (time.monotonic() - started_at) % 10 < 0.5:
            print(f"[record] control_hz={sim.control_hz:.1f} sim={sim.data.time:.1f}s "
                  f"overruns={sim.tick_overruns}", flush=True)
        if sim.mission.finished or sim.mission.mission_time >= args.mission_seconds + 2.0:
            break
        if time.monotonic() - started_at > args.mission_seconds * 4.0 + 120.0:
            print("[record] wall-clock guard hit", flush=True)
            break

    state.stop.set()
    sim.join(timeout=10.0)
    if recorder is not None:
        recorder.close()
        size = pathlib.Path(args.out).stat().st_size / 1e6
        print(f"[record] video saved: {args.out} ({size:.1f} MB, {recorder.written} frames, "
              f"{recorder.dropped} dropped)", flush=True)
    scoring = sim.scoring.evaluate(sim.cargo)
    print(f"[record] mission scoring: {scoring}", flush=True)
    print(f"[record] wall time: {time.monotonic() - started_at:.1f} s", flush=True)
    print(f"[record] finished={sim.mission.finished} mission_time={sim.mission.mission_time:.1f} "
          f"delivery_failures={sim.mission.delivery_failures} pick_failures={sim.mission.pick_failures}",
          flush=True)
    print(f"[record] state.error={state.error}", flush=True)
    for entry in sim.mission.logs[-6:]:
        print(f"[record] last log {entry['t']:6.1f}s [{entry['kind']}] {entry['text']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

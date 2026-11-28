"""Record the full ROBOCON logistics mission from an offscreen 1080p camera.

The simulator renders in the browser by default; this script drives the same
server-side MuJoCo loop with an EGL offscreen renderer so the whole transport
run can be captured as a video without a browser.

Run with the project environment and an OpenGL backend:
    MUJOCO_GL=egl ./scripts/with_project_env.sh python scripts/record_mission.py \
        --out build/recordings/mission_1080p.mp4
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time
import types

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "build/recordings/mission_1080p.mp4"))
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--mission-seconds", type=float, default=180.0)
    parser.add_argument("--camera-distance", type=float, default=3.4)
    parser.add_argument("--camera-elevation", type=float, default=-18.0)
    parser.add_argument("--camera-azimuth", type=float, default=115.0)
    parser.add_argument("--dry-run", action="store_true", help="run the mission without writing video")
    args = parser.parse_args()

    import imageio_ffmpeg
    import mujoco

    from sim import app as simapp

    state = simapp.SimState()
    sim_args = types.SimpleNamespace(
        host="127.0.0.1", port=0, width=args.width, height=args.height,
        no_open=True, no_autostart=False,
    )
    sim = simapp.Simulator(state, sim_args)
    sim.load()
    print(f"[record] policy: {simapp.POLICY.name}", flush=True)

    out = pathlib.Path(args.out)
    encoder = None
    if not args.dry_run:
        out.parent.mkdir(parents=True, exist_ok=True)
        encoder = subprocess.Popen(
            [
                imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{args.width}x{args.height}", "-r", str(args.fps), "-i", "-",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                "-pix_fmt", "yuv420p", str(out),
            ],
            stdin=subprocess.PIPE,
        )
        print(f"[record] writing {out} at {args.width}x{args.height}@{args.fps}", flush=True)

    renderer: dict[str, object] = {}
    original_tick = sim._tick

    def tick(dt: float) -> None:
        original_tick(dt)
        if encoder is None:
            return
        if not renderer:
            sim.model.vis.global_.offwidth = args.width
            sim.model.vis.global_.offheight = args.height
            view = mujoco.MjvCamera()
            mujoco.mjv_defaultFreeCamera(sim.model, view)
            view.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            view.trackbodyid = sim.model.body("base_link").id
            view.distance = args.camera_distance
            view.elevation = args.camera_elevation
            view.azimuth = args.camera_azimuth
            renderer["camera"] = view
            renderer["renderer"] = mujoco.Renderer(sim.model, args.height, args.width)
        renderer["renderer"].update_scene(sim.data, camera=renderer["camera"])
        frame = renderer["renderer"].render()
        encoder.stdin.write(np.ascontiguousarray(frame).tobytes())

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
        if encoder is not None:
            encoder.stdin.flush()
        for entry in sim.mission.logs:
            key = (entry["t"], entry["text"])
            if key in printed:
                continue
            printed.add(key)
            print(f"[mission {entry['t']:6.1f}s] {entry['text']}", flush=True)
        if sim.mission.finished or sim.mission.mission_time >= args.mission_seconds + 2.0:
            break
        if time.monotonic() - started_at > args.mission_seconds * 4.0 + 60.0:
            print("[record] wall-clock guard hit", flush=True)
            break

    state.stop.set()
    sim.join(timeout=10.0)
    if encoder is not None:
        encoder.stdin.close()
        encoder.wait(timeout=300)
        print(f"[record] video saved: {out} ({out.stat().st_size/1e6:.1f} MB)", flush=True)
    scoring = sim.scoring.evaluate(sim.cargo)
    print(f"[record] mission scoring: {scoring}", flush=True)
    print(f"[record] wall time: {time.monotonic() - started_at:.1f} s", flush=True)
    print(f"[record] finished={sim.mission.finished} mission_time={sim.mission.mission_time:.1f} "
          f"delivery_failures={sim.mission.delivery_failures} pick_failures={sim.mission.pick_failures}", flush=True)
    print(f"[record] state.error={state.error}", flush=True)
    for entry in sim.mission.logs[-6:]:
        print(f"[record] last log {entry['t']:6.1f}s [{entry['kind']}] {entry['text']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

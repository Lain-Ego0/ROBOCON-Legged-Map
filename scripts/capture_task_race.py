"""Capture one full autonomous task-race run into a replay archive.

The simulator normally renders in the browser.  For a competition video we want
a fixed 1080p60 timeline with burned-in stage labels, which is easier to cut
from a replay than from a live capture: the control loop only appends snapshots
to arrays (no rendering), and a separate renderer turns the archive into frames
later.  One archive can therefore be re-rendered with a different camera, speed
or label style without re-running the 3-minute match.

Recorded per 50 Hz control tick:
    qpos       full model state (robot, arms, cargo, all free bodies)
    t          mission clock in seconds
    stage      index into ``STAGES`` below
    carried    boxes currently welded to the arms
    score      rule-book score (sampled at 5 Hz)

Usage:
    ./scripts/with_project_env.sh python scripts/capture_task_race.py \
        --out build/recordings/task_race_replay.npz
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import types

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Stage table shared with the renderer (index order is written into the archive).
STAGES = [
    ("ready", "READY", "准备"),
    ("approach", "APPROACH", "前往取箱"),
    ("pick", "PICK", "吸盘取箱"),
    ("lift", "LIFT", "举升"),
    ("haul", "HAUL", "载运"),
    ("place", "PLACE", "投放"),
    ("return", "RETURN", "返回"),
    ("finish", "FINISH", "完成"),
]
STAGE_INDEX = {key: i for i, (key, _, _) in enumerate(STAGES)}


def stage_of(mission) -> int:
    """Map the live controller state onto the coarse stage table."""
    if mission.finished:
        return STAGE_INDEX["finish"]
    if not mission.started:
        return STAGE_INDEX["ready"]
    task = mission.task
    if task is None:
        return STAGE_INDEX["ready"]  # decision tree is between tasks
    name = getattr(task.t, "name", "")
    state = getattr(task.t, "state", "")
    if name == "pick":
        if state == "reach":
            return STAGE_INDEX["pick"]
        if state == "lift":
            return STAGE_INDEX["lift"]
        return STAGE_INDEX["approach"]
    if name == "deliver":
        if state in ("lower", "raise", "retreat"):
            return STAGE_INDEX["place"]
        return STAGE_INDEX["haul"]
    if name == "return":
        return STAGE_INDEX["return"]
    return STAGE_INDEX["ready"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "build/recordings/task_race_replay.npz"))
    parser.add_argument("--mission-seconds", type=float, default=180.0,
                        help="hard stop for the match clock")
    parser.add_argument("--max-seconds", type=float, default=0.0,
                        help="smoke-test stop after this many wall seconds")
    args = parser.parse_args()

    from sim import app as simapp
    from sim.config import SCENE

    state = simapp.SimState()
    sim_args = types.SimpleNamespace(
        host="127.0.0.1", port=0, width=1920, height=1080,
        no_open=True, no_autostart=False,
    )
    sim = simapp.Simulator(state, sim_args)
    sim.load()
    print(f"[capture] policy: {simapp.POLICY.name}", flush=True)

    qpos_log: list[np.ndarray] = []
    time_log: list[float] = []
    stage_log: list[int] = []
    carried_log: list[int] = []
    score_log: list[float] = []
    logs: list[dict] = []

    original_tick = sim._tick
    original_log = sim.mission.log

    def log(text, kind="info"):
        original_log(text, kind)
        logs.append({"t": round(float(sim.mission.mission_time), 2), "kind": kind, "text": text})

    def tick(dt: float) -> None:
        original_tick(dt)
        tick_index = len(time_log)
        qpos_log.append(np.array(sim.data.qpos, dtype=np.float32, copy=True))
        time_log.append(float(sim.mission.mission_time))
        stage_log.append(stage_of(sim.mission))
        carried_log.append(int(sim.cargo.carried_count))
        if tick_index % 10 == 0 or tick_index == 0:
            score_log.append(float(sim.scoring.evaluate(sim.cargo)["total"]))
        else:
            score_log.append(score_log[-1])

    sim.mission.log = log
    sim._tick = tick
    sim.start()

    deadline = time.monotonic() + 30.0
    while sim.glim_pose is None and time.monotonic() < deadline and not state.stop.is_set():
        time.sleep(0.2)
    if sim.glim_pose is None:
        print("[capture] GLIM pose unavailable; the robot would not drive", flush=True)
    sim.started = True
    sim.mission.start()
    print("[capture] mission started", flush=True)

    printed = 0
    started_at = time.monotonic()
    while not state.stop.is_set():
        time.sleep(0.25)
        while printed < len(logs):
            entry = logs[printed]
            printed += 1
            print(f"[mission {entry['t']:6.1f}s] {entry['text']}", flush=True)
        elapsed = time.monotonic() - started_at
        if sim.mission.finished or sim.mission.mission_time >= args.mission_seconds:
            break
        if args.max_seconds and elapsed >= args.max_seconds:
            print("[capture] smoke-test limit reached", flush=True)
            break
        if elapsed > args.mission_seconds * 4.0 + 120.0:
            print("[capture] wall-clock guard hit", flush=True)
            break

    state.stop.set()
    sim.join(timeout=10.0)

    qpos = np.asarray(qpos_log, dtype=np.float32)
    scoring = sim.scoring.evaluate(sim.cargo)
    meta = {
        "fps_control": 50.0,
        "nq": int(qpos.shape[1]) if qpos.size else 0,
        "frames": int(qpos.shape[0]),
        "mission_time": float(sim.mission.mission_time),
        "finished": bool(sim.mission.finished),
        "stages": [{"key": k, "en": en, "zh": zh} for k, en, zh in STAGES],
        "score": scoring,
        "delivery_failures": int(sim.mission.delivery_failures),
        "pick_failures": [int(x) for x in sorted(sim.mission.unreachable)],
        "policy": simapp.POLICY.name,
        "scene": str(SCENE),
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        qpos=qpos,
        t=np.asarray(time_log, dtype=np.float32),
        stage=np.asarray(stage_log, dtype=np.uint8),
        carried=np.asarray(carried_log, dtype=np.uint8),
        score=np.asarray(score_log, dtype=np.float32),
        meta=np.asarray(json.dumps(meta)),
        logs=np.asarray(json.dumps(logs)),
    )
    print(f"[capture] saved {out} ({out.stat().st_size / 1e6:.1f} MB, "
          f"{qpos.shape[0]} ticks, {sim.mission.mission_time:.1f} s sim)", flush=True)
    print(f"[capture] score {scoring['total']:.0f}/{scoring['max']:.0f} "
          f"finished={sim.mission.finished}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

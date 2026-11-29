# ROBOCON 2027 Legged Robot Simulator

**English** · [简体中文](README.zh-CN.md)

A physics-accurate digital twin of the ROBOCON 2027 field: a quadruped driven by a
learned locomotion policy, two joint-driven vacuum-cup arms, a depth camera for box
perception and GLIM LiDAR-inertial localization — all simulated in MuJoCo and
rendered in the browser with MuJoCo WASM + Three.js.

![Dashboard](docs/media/dashboard.png)

The Python process owns physics, policy inference, perception and planning at 50 Hz;
the browser only receives a ~0.5 kB pose packet per control step and runs forward
kinematics on the same compiled model, so the 3D view stays in lock-step with the
simulator without streaming video.

---

## At a glance

| | |
| --- | --- |
| Control rate | 50 Hz (physics 500 Hz, implicit-fast integrator) |
| Locomotion | S-Dog SuperMimic blind velocity policy, ONNX, 47 obs × 5-frame history |
| Arms | 2 × 4-DoF (yaw / shoulder / elbow / wrist), position actuators, vacuum cups |
| Perception | D435i-style depth camera, 160 × 90 rays, 87° × 58°, 10 Hz, 3 m range |
| Localization | GLIM CPU (GICP odometry, sub-maps, pose-graph loop closure), 16-beam / 10 Hz LiDAR + 500 Hz IMU |
| Cargo | 8 × 200 mm / 0.3 kg boxes, carry limit 2, stacking supported |
| Field | 21 m × 6 m task arena plus the obstacle course |
| Runtime | CPU only — no CUDA, no NVIDIA driver, no ROS |

## Feature tour

### Mission mode — autonomous cargo logistics

Eight boxes are spread over the storage area. The decision tree picks a category,
plans a collision-free approach, aligns the base, lowers a suction cup onto the box
top and carries it to the matching home zone; two boxes of the same class are stacked.
A full run is scored with the rule book.

![Storage area](docs/media/storage.png)

### Dual suction arms — real joints, real contact

Each arm is a four-joint chain rooted on `base_link`; the wrist keeps the cup face
vertical (`wrist = -(yaw + shoulder + elbow)`). Grasping activates a rigid MuJoCo
`weld` whose relative pose is measured at the instant the cup touches the box, so the
box follows the cup in **both** position and orientation while keeping every external
collision (robot body, legs, other cargo, walls, floor).

![Dual-arm carry](docs/media/arm-carry.gif)

### Depth camera — the controller never reads ground truth

The body-mounted D435i-style camera casts 160 × 90 rays and fits box-top centres from
the returned points; colour stands in for instance segmentation. The mission plans,
approaches and stacks using `PerceptionWorld.position()`, not `data.xpos`. The same
frame is streamed to the dashboard as an RGB-D / depth panel with detections.

![Depth camera](docs/media/depth.png)

### GLIM 3D LiDAR-inertial localization

A 16-beam, 10 Hz spinning-LiDAR model and a 500 Hz IMU are piped to a native GLIM
process (separate CPU process, binary IPC). Navigation uses only the GLIM pose; a
guard rejects out-of-field poses and single-update jumps larger than the robot can
travel, and the controller stops when the pose is stale instead of driving blind.

### Live dashboard

Decision tree, box inventory and score, GLIM health, LiDAR map, depth camera, motor
commands and mission log are all live. A legacy 2D range-inertial estimate is kept as
a diagnostic only.

![Mission capture](docs/media/mission.gif)

### Two independent front-ends

The mission and the obstacle course are **separate simulators** with their own
scene, policy, page and port — no shared world, no shared state:

| | Mission | Obstacle |
| --- | --- | --- |
| Entry point | `python -m sim.app` (`./run_sim.sh`) | `python -m sim.obstacle_app` (`./run_obstacle.sh`) |
| Page | <http://127.0.0.1:8731/> | <http://127.0.0.1:8732/> |
| Scene | field + robot + two suction arms + 8 boxes | field + robot only |
| Policy | flat-terrain checkpoint | rough-terrain checkpoint |
| Control | decision tree, pick & place | reference-trajectory tracking |

The obstacle page tracks a **manually authored reference route** (`sim/routes/*.json`),
builds a 2.5-D elevation map from the LiDAR and depth points, and uses it to slow
down or stop before steps the robot cannot clear. Details and the shared/distinct
module map: [`sim/docs/obstacle.md`](sim/docs/obstacle.md).

![Obstacle course](docs/media/obstacle.png)

The dashboard still offers manual driving (WASD + QE) on the mission page for free
exploration.

## Quick start

```bash
git clone git@github.com:Lain-Ego0/ROBOCON-Legged-Map.git
cd ROBOCON-Legged-Map

# Simulation only (no GLIM): fastest way to see the field
./scripts/setup_env.sh --python-only
./run_sim.sh --port 8731 --no-open
```

Open <http://127.0.0.1:8731/>. Confirm the storage layout in the dashboard (edit → confirm),
then press **Start** to launch the autonomous mission.

For the full 3D-localization chain, build CPU GLIM as well — this is the mode the
autonomous mission actually runs in:

```bash
./scripts/setup_env.sh          # creates the env, builds GLIM, runs its self-check
./run_sim.sh --port 8731 --no-open
```

The obstacle course is a second, independent simulator and page:

```bash
./run_obstacle.sh --port 8732 --no-open   # http://127.0.0.1:8732/
```

It uses the rough-terrain checkpoint shipped in `sim/assets/sdog_supermimic_rough.onnx`
and the reference route in `sim/routes/obstacle_default.json`
(regenerate with `./scripts/with_project_env.sh python scripts/make_route.py`).

## Installation

### Requirements

- Linux x86-64 (developed on Ubuntu 24.04), `glibc >= 2.28`
- [Miniforge / Miniconda](https://conda-forge.org/download/) on `PATH`
- `git`, `cmake`, a C++17 compiler, `ldd`
- A WebGL2-capable browser
- No GPU and no CUDA Toolkit are required

### One-command setup

`scripts/setup_env.sh` creates **one** Conda environment at `build/robocon-env`
(Python 3.12, CPU PyTorch, MuJoCo 3.17, build toolchain), then builds the CPU GLIM
chain into `build/`:

```bash
./scripts/setup_env.sh                # full: Python + CPU GLIM + validation
./scripts/setup_env.sh --python-only  # Python only, GLIM skipped
```

The script is idempotent: an existing environment is reused.

### What the full setup builds

| Path (all git-ignored) | Contents |
| --- | --- |
| `build/robocon-env/` | the single Conda environment used by every command |
| `build/glim-upstream/` | pinned GLIM source (`1a197c9`) |
| `build/glim-conda-source/` | GLIM source with this repo's API patches |
| `build/glim-conda-deps/` | CPU `gtsam_points` install |
| `build/glim-conda-runtime/` | `mujoco_glim_bridge` binary and shared libraries |

Environment pins live in [`slam3d/native-environment.yml`](slam3d/native-environment.yml);
build details and troubleshooting are in
[`sim/docs/reproduction.md`](sim/docs/reproduction.md) (Chinese) and
[`slam3d/README.md`](slam3d/README.md).

### Verify the installation

```bash
./scripts/with_project_env.sh python scripts/check_sim.py   # scene + arm + grasp checks
./slam3d/validate_glim.sh                                   # GLIM runtime dependency check
```

`check_sim.py` builds the scene, drives both arms through a real top grasp, and
asserts cup placement, link clearance, rigid grasp behaviour and stow height.

### Browser assets

`sim/web/vendor/` (Three.js + MuJoCo WASM) is not committed. It is already present in
a normal checkout; after a fresh clone run:

```bash
./scripts/vendor_web_assets.sh
```

The script fetches the exact npm versions that match the Python MuJoCo wheel.

### Run without a browser

```bash
./scripts/with_project_env.sh python -m sim.app --port 8731 --no-open
```

All entry points must go through `scripts/with_project_env.sh` (or `run_sim.sh`,
which does it for you). It strips any inherited virtualenv, activates
`build/robocon-env`, and verifies `sys.prefix` so a stray `.venv` can never pick the
wrong interpreter.

## Command reference

| Command | Purpose |
| --- | --- |
| `./run_sim.sh [--port 8731] [--no-open]` | start the mission simulator + web UI |
| `./run_obstacle.sh [--port 8732] [--no-open]` | start the obstacle simulator + web UI |
| `./scripts/setup_env.sh [--python-only]` | create the Conda env, optionally build CPU GLIM |
| `./scripts/with_project_env.sh <cmd>` | run any command inside the project environment |
| `./scripts/with_project_env.sh python scripts/check_sim.py` | scene / arm / grasp acceptance checks |
| `./scripts/with_project_env.sh python scripts/record_mission.py --out build/recordings/mission.mp4` | render an offscreen 1080p mission video |
| `./scripts/vendor_web_assets.sh` | fetch Three.js + MuJoCo WASM into `sim/web/vendor/` |
| `./scripts/cleanup_envs.sh [--apply]` | list (or delete) legacy env/build trees |
| `./slam3d/build_glim.sh` | rebuild just the CPU GLIM bridge |
| `./slam3d/validate_glim.sh` | verify the GLIM binary's shared libraries |
| `./scripts/with_project_env.sh python scripts/make_route.py` | expand the obstacle checkpoints into a reference route |
| `./scripts/with_project_env.sh python slam3d/replay_mujoco.py` | replay recorded scans through GLIM |

Useful simulator flags: `--port`, `--host`, `--width`, `--height`, `--no-open`,
`--no-autostart`.

## Project layout

| Path | Responsibility |
| --- | --- |
| [`sim/app.py`](sim/app.py) | mission simulator loop, telemetry, GLIM integration |
| [`sim/obstacle_app.py`](sim/obstacle_app.py) | obstacle simulator loop (route tracking, elevation map) |
| [`sim/web_server.py`](sim/web_server.py) | HTTP front-end shared by both simulators |
| [`sim/state.py`](sim/state.py) | shared front-end state (pose packet, telemetry, flags) |
| [`sim/route.py`](sim/route.py) | reference trajectory + pure-pursuit tracker |
| [`sim/terrain.py`](sim/terrain.py) | elevation map, depth point cloud, terrain queries |
| [`sim/scene.py`](sim/scene.py) | composes `scene.xml` from field + robot + arms + cargo |
| [`sim/robot.py`](sim/robot.py) | SuperMimic ONNX policy, observations, PD actuation |
| [`sim/arms.py`](sim/arms.py) | arm IK, joint slewing, cup pose, grasp coverage |
| [`sim/cargo.py`](sim/cargo.py) | box bodies, weld-based grasp, release, stacking state |
| [`sim/mission.py`](sim/mission.py) | decision tree, pick/deliver/return state machines, scoring |
| [`sim/planning.py`](sim/planning.py) | occupancy grid, A*, pure pursuit with stuck detection |
| [`sim/perception.py`](sim/perception.py) | ray-cast depth camera, box detection, association |
| [`sim/localization.py`](sim/localization.py) | 3D LiDAR/IMU sensor models, GLIM front-end glue, 2D diagnostic localizer |
| [`sim/glim_bridge.py`](sim/glim_bridge.py) | bounded IPC bridge to the native GLIM process |
| [`sim/minimap.py`](sim/minimap.py) | rendered tactical field map |
| [`sim/config.py`](sim/config.py) | geometry, ports, scoring and sensor constants |
| [`sim/web/`](sim/web) | mission dashboard (`index.html`), obstacle dashboard (`obstacle.html`) and the shared WASM + Three.js viewer |
| [`sim/routes/`](sim/routes) | hand-authored reference trajectories |
| [`slam3d/`](slam3d) | GLIM build, patches, configs and validation |
| [`scripts/`](scripts) | environment setup, checks, recording, asset vendoring |

## How it works

1. **Sensor step.** Every 20 ms the control loop advances ten physics steps of 2 ms,
   collecting 500 Hz IMU samples and a 10 Hz spinning-LiDAR scan.
2. **Localization.** Scans and IMU samples are streamed to the GLIM process over a
   bounded queue; returned 6-DoF poses are re-anchored into the field frame and
   dead-reckoned over their age for control.
3. **Decision.** The mission tree selects a box, plans with A* against every cargo
   box (plus walls), then runs approach → final → align → reach → lift.
4. **Manipulation.** Arm IK targets a world-space cup pose; a grasp is accepted only
   when the cup rim is fully inside the 200 mm box top, then a rigid weld carries it.
5. **Rendering.** `qpos` (plus mocap-free arms) is published at 50 Hz; the browser
   runs `mj_kinematics` and draws the scene with PBR materials and shadows.

## HTTP API

The dashboard is a thin client over a small JSON API — handy for scripting:

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/api/config` | GET | field layout, modes, categories, camera presets |
| `/api/state` | GET | full telemetry (pose, GLIM, cargo, arms, score, logs) |
| `/api/pose` | GET | binary pose packet for the WASM viewer |
| `/api/mission` | POST | `start` / `pause` / `resume` / `reset` / `relocalize` |
| `/api/storage-layout` | POST | confirm the 8 storage positions before a run |
| `/api/mode` | POST | `logistics` / `obstacle` / `manual` (mission page) |
| `/api/obstacle` | POST | `start` / `pause` / `resume` / `reset` / `relocalize` (obstacle page) |
| `/api/camera` | POST | `chase` / `top` / `wide` / `orbit` (+ orbit deltas) |
| `/api/keys` | POST | manual driving keys |
| `/scene.mjb`, `/map.png`, `/api/perception.jpg` | GET | compiled model, tactical map, depth panel |

## Configuration

Most constants live in [`sim/config.py`](sim/config.py): arena and storage layout,
home zones, arm dimensions and stand-offs, grasp tolerances, LiDAR profile
(`ROBOCON_LIDAR_PROFILE` = `realtime` / `balanced` / `high_fidelity`), camera presets,
command envelope, mission duration and score values.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Page stuck on “loading MuJoCo WASM” | `sim/web/vendor/`, `/scene.mjb`, browser console; run `./scripts/vendor_web_assets.sh` |
| Localization stuck at “initializing” | `glim_status.error`, `/tmp/robocon-glim-bridge.log`, `./slam3d/validate_glim.sh` |
| Autonomous mode sends zero velocity | pose age / `glim_valid`; a stale pose stops the base by design |
| Dropped scans keep rising | CPU load or lidar ray budget; do not enlarge the queue |
| Port already in use | `ss -ltnp`; pick another `--port` |

## License

The simulator code in this repository is provided for the ROBOCON 2027 team.
Third-party components keep their own licenses: MuJoCo (Apache-2.0), Three.js (MIT),
GLIM (MIT), gtsam_points (MIT). Box label images are cropped from the ROBOCON 2027
rule book for this simulation only.

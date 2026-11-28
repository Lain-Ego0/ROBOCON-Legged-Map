"""Static and kinematic checks for the rule-book cargo boxes and suction arms.

Run with the project environment:
    ./scripts/with_project_env.sh python scripts/check_sim.py
"""
from __future__ import annotations

import pathlib
import sys

import mujoco
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim.arms import ArmController  # noqa: E402
from sim.config import CARGO_MASS, POLICY, START_LOGISTICS  # noqa: E402
from sim.robot import SdogPolicy  # noqa: E402


def _segment_box_clearance(a, b, center, half=0.1) -> float:
    best = 1e9
    for t in np.linspace(0.0, 1.0, 41):
        p = a + (b - a) * t
        q = np.abs(p - center) - half
        outside = np.maximum(q, 0.0)
        d = float(np.linalg.norm(outside))
        if np.all(q <= 0.0):
            d = -float(np.min(np.abs(q)))
        best = min(best, d)
    return best


def main() -> int:
    model = mujoco.MjModel.from_xml_path(str(ROOT / "sim/assets/scene.xml"))
    data = mujoco.MjData(model)
    assert abs(CARGO_MASS - 0.30) < 1e-9
    assert model.nmocap == 0, "arms must be real joint chains, not mocap bodies"

    for tag in ("L", "R"):
        for joint in ("yaw", "shoulder", "elbow", "wrist_joint"):
            jid = model.joint(f"arm_{tag}_{joint}").id
            assert int(model.jnt_type[jid]) == 3, f"arm_{tag}_{joint} must be a hinge"
            aid = model.actuator(f"arm_{tag}_{joint.removesuffix('_joint')}").id
            assert int(model.actuator_trnid[aid][0]) == jid, "joint must be actuator-driven"

    for i in range(8):
        body = model.body(f"block_{i}")
        gid = model.geom(f"block_{i}_geom").id
        assert abs(float(model.body_mass[body.id]) - 0.30) < 1e-6
        assert int(model.geom_contype[gid]) & 4, "cargo must collide with cargo"
        assert int(model.geom_contype[gid]) & 1, "cargo must collide with field/walls"
        assert int(model.geom_conaffinity[gid]) & 2, "cargo must collide with the robot"

    # Robot -> box contact.
    root = model.joint("root")
    a = int(model.jnt_qposadr[root.id])
    box = model.body("block_0")
    data.qpos[a:a + 3] = [9.3, -1.5, 0.15]
    data.qpos[a + 3:a + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)
    block_gid = model.geom("block_0_geom").id
    robot_box = sum(
        1 for k in range(data.ncon)
        if block_gid in (int(data.contact[k].geom1), int(data.contact[k].geom2))
    )
    assert robot_box, "teleporting the robot through a box must produce contacts"

    # Box -> wall contact.
    joint = model.joint("block_0_joint")
    qa = int(model.jnt_qposadr[joint.id])
    data.qpos[a:a + 3] = [0, 0, 0.4]
    mujoco.mj_forward(model, data)
    data.qpos[qa:qa + 3] = [14.05, 0.0, 0.101]
    data.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)
    box_wall = any(
        (model.geom(c.geom1).name or "").startswith("extra_wall")
        or (model.geom(c.geom2).name or "").startswith("extra_wall")
        for c in data.contact[:data.ncon]
    )
    assert box_wall, "a box pushed into the field wall must collide"

    # Both actuated arms must reach a top grasp and lift the box high while the
    # locomotion policy holds its stance.
    robot = SdogPolicy(model, data, POLICY)
    robot.reset(START_LOGISTICS, 0)
    for _ in range(100):
        mujoco.mj_step(model, data)
    arms = ArmController(model, data)
    base, quat, _ = robot.pose()
    arms.reset(base, quat)

    def pre_step():
        pos, orientation, _ = robot.pose()
        arms.step(0.002, pos, orientation)

    for _ in range(300):
        robot.infer_step(np.zeros(3, dtype=np.float32), pre_step=pre_step)
    base, quat, _ = robot.pose()
    for side in (1, -1):
        arms.pick(side, np.array([base[0] + 0.42, base[1] + side * 0.28, 0.101]))
    for _ in range(320):
        robot.infer_step(np.zeros(3, dtype=np.float32), pre_step=pre_step)
    for side in (1, -1):
        assert arms.is_reached(side, 0.09), f"arm {side} failed to reach the box top"
        arms.carry(side)
    for _ in range(360):
        robot.infer_step(np.zeros(3, dtype=np.float32), pre_step=pre_step)
    base, quat, _ = robot.pose()
    heights = [arms.carried_box_pose(side, quat)[0][2] for side in (1, -1)]
    assert min(heights) > 0.50, "suction-carried boxes must sit high above the body"
    for side, tag in ((1, "L"), (-1, "R")):
        box = arms.carried_box_pose(side, quat)[0]
        mount = data.xpos[model.body(f"arm_{tag}_mount").id].copy()
        elbow = data.xpos[model.body(f"arm_{tag}_fore").id].copy()
        wrist = data.xpos[model.body(f"arm_{tag}_wrist").id].copy()
        clearance = min(
            _segment_box_clearance(mount, elbow, box),
            _segment_box_clearance(elbow, wrist, box),
        )
        assert clearance > 0.03, f"arm {tag} intersects its carried box (clearance {clearance:.3f} m)"

    print(
        "scene OK: 8 cargo bodies @0.3 kg collide with robot/walls; "
        "8 single-axis arm joints are actuator-driven; pick reached and "
        f"box carry height {max(heights):.3f} m, arm-box clearance OK"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

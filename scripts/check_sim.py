"""Static and dynamic checks for the cargo boxes and compact suction arms.

Run with the project environment:
    ./scripts/with_project_env.sh python scripts/check_sim.py

The dynamic part drives both arms through a real top grasp and carry with the
locomotion policy holding stance.  It checks that

* the cups touch the box tops instead of stopping several centimetres above,
* the arm links never scrape a box on the way down,
* the carried boxes are rigidly welded to the cup: the relative pose measured
  at the grasp never changes, so the box turns with the wrist yaw joint,
* the stowed cups sit above a two-box stack.
"""
from __future__ import annotations

import math
import pathlib
import sys

import mujoco
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim.arms import ArmController, nearest_angle, quat_rotate_inv  # noqa: E402
from sim.cargo import CargoManager  # noqa: E402
from sim.config import (  # noqa: E402
    ARM_CUP_OFFSET, ARM_LINK_FORE, ARM_LINK_UPPER,
    ARM_RETRACT_LIFT, CARGO_HALF_SIZE, CARGO_MASS, POLICY,
)
from sim.perception import PerceptionWorld  # noqa: E402
from sim.robot import SdogPolicy, quat_to_yaw  # noqa: E402

CONTROL_DT = 0.02
GROUND_CENTER_Z = CARGO_HALF_SIZE + 0.001


def _segment_box_clearance(a, b, center, half=CARGO_HALF_SIZE) -> float:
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


def _yaw(q) -> float:
    return math.degrees(quat_to_yaw(np.asarray(q, dtype=np.float64)))


def _control_step(model, data, robot, arms, cargo, command):
    pos, quat, _ = robot.pose()
    arms.step(CONTROL_DT, pos, quat)
    robot.infer_step(np.asarray(command, dtype=np.float32))


def _relative_pose(parent_pos, parent_quat, child_pos, child_quat):
    """child pose expressed in the parent frame (scalar-first quaternions)."""
    q = np.asarray(parent_quat, dtype=np.float64)
    qw, qx, qy, qz = q
    # inverse rotation applied to the position delta
    xyz = np.array([qx, qy, qz])
    delta = np.asarray(child_pos, dtype=np.float64) - np.asarray(parent_pos, dtype=np.float64)
    rel_p = delta - 2.0 * qw * np.cross(xyz, delta) + 2.0 * np.cross(xyz, np.cross(xyz, delta))
    conj = np.array([qw, -qx, -qy, -qz])
    a, b = conj, np.asarray(child_quat, dtype=np.float64)
    rel_q = np.array([
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ])
    return rel_p, rel_q / max(1e-12, float(np.linalg.norm(rel_q)))


def _angle_between(q1, q2) -> float:
    dot = abs(float(np.dot(np.asarray(q1, dtype=np.float64), np.asarray(q2, dtype=np.float64))))
    return math.degrees(2.0 * math.acos(min(1.0, dot)))


def _arm_box_contacts(model, data, tag: str):
    """Contacts between one arm's collision geoms and any cargo box."""
    hits = []
    for c in data.contact[:data.ncon]:
        g1, g2 = int(c.geom1), int(c.geom2)
        n1 = model.geom(g1).name or ""
        n2 = model.geom(g2).name or ""
        if n1.startswith(f"arm_{tag}_"):
            hit = n2.startswith("block_")
        elif n2.startswith(f"arm_{tag}_"):
            hit = n1.startswith("block_")
        else:
            continue
        if hit:
            hits.append((n1, n2, float(c.dist)))
    return hits


def main() -> int:
    model = mujoco.MjModel.from_xml_path(str(ROOT / "sim/assets/scene.xml"))
    data = mujoco.MjData(model)
    assert abs(CARGO_MASS - 0.30) < 1e-9
    assert model.nmocap == 0, "arms must be real joint chains, not mocap bodies"

    # A target that crosses the rear half-plane must take the short way round,
    # not unwind through a full revolution.
    assert abs(nearest_angle(3.0, -3.0) + 3.2831853) < 1e-4
    assert abs(nearest_angle(0.2, 6.0) - 6.4831853) < 1e-4

    # Compact envelope: an oversized arm produces a long cantilever that
    # scrapes stacks and makes the carry pose look like a crane.
    assert ARM_LINK_UPPER + ARM_LINK_FORE <= 0.52, "arm links are too long"
    assert ARM_CUP_OFFSET <= ARM_LINK_FORE * 0.5, "suction stem is too long"
    assert 0.10 <= ARM_RETRACT_LIFT <= 0.16, (
        "retract lift must clear a stacked box but stay inside the compact arm workspace"
    )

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

    # ---------------------------------------------------------- dynamic pick
    robot = SdogPolicy(model, data, POLICY)
    robot.reset((5.0, 0.0, 0.34), 0.0)
    for _ in range(100):
        mujoco.mj_step(model, data)
    cargo = CargoManager(model, data)

    # Released/free cargo is a normal physical body: field/wall, robot, cargo
    # and arm.  There is no artificial "scored cargo" exception.
    for box in cargo.cargo[:2]:
        cargo._collision(box, True)
        gid = box.geom_id
        assert int(model.geom_contype[gid]) == 5
        assert int(model.geom_conaffinity[gid]) == 15
        assert int(model.geom_contype[gid]) & 4, "cargo must collide with cargo"
        assert int(model.geom_conaffinity[gid]) & 2, "cargo must collide with the robot"
        assert int(model.geom_conaffinity[gid]) & 8, "cargo must collide with the arms"

    # A held box keeps every external collision, including robot and arm links;
    # only the suction-cup interface is excluded (the weld represents the grasp).
    held = cargo.cargo[0]
    cargo._collision(held, True, held=True)
    hid = held.geom_id
    assert int(model.geom_contype[hid]) == 64
    assert int(model.geom_conaffinity[hid]) == 79
    assert int(model.geom_conaffinity[hid]) & 2, "held box must collide with the robot"
    assert int(model.geom_conaffinity[hid]) & 8, "held box must collide with arm links"
    assert int(model.geom_conaffinity[hid]) & 4, "held box must collide with other cargo"
    assert int(model.geom_conaffinity[hid]) & 1, "held box must collide with the field"
    cup_gid = model.geom("arm_L_cup_bellows_geom").id
    assert int(model.geom_contype[cup_gid]) == 32
    assert not (int(model.geom_contype[cup_gid]) & int(model.geom_conaffinity[hid])), (
        "held box must not collide with its own suction cup"
    )
    assert not (int(model.geom_contype[hid]) & int(model.geom_conaffinity[cup_gid])), (
        "held box must not collide with its own suction cup"
    )
    cargo.reset()

    # Depth-camera box world model: the controller must be able to recover box
    # centres from sensor data, not from data.xpos.  Validate the detection
    # against truth here; the mission itself uses the perceived positions.
    root_adr = robot.qpos_adr
    data.qpos[root_adr:root_adr + 3] = [7.6, 0.0, 0.32]
    data.qpos[root_adr + 3:root_adr + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)
    perception = PerceptionWorld(model, data, cargo)
    detections = perception.update(np.array([7.6, 0.0, 0.32]), np.array([1.0, 0.0, 0.0, 0.0]), 0.0)
    assert len(detections) >= 6, f"depth camera saw only {len(detections)} boxes"
    assert {d.category for d in detections} == {"food", "tool", "instrument", "medicine"}
    camera_boxes = len(detections)
    for box in cargo.cargo:
        error = float(np.linalg.norm(perception.position(box) - cargo.position(box)))
        assert error < 0.08, f"perceived box #{box.index} is {error:.3f} m from truth"
    # Restore the open-ground pose for the arm tests below.
    data.qpos[root_adr:root_adr + 3] = [5.0, 0.0, 0.34]
    data.qpos[root_adr + 3:root_adr + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)

    # Open flat ground for the two test boxes, one on each flank.
    pairs = ((2, 1), (5, -1))
    for idx, side in pairs:
        c = cargo.cargo[idx]
        data.qpos[c.qpos_adr:c.qpos_adr + 3] = [5.42, side * 0.28, GROUND_CENTER_Z]
        data.qpos[c.qpos_adr + 3:c.qpos_adr + 7] = [1, 0, 0, 0]
        data.qvel[c.dof_adr:c.dof_adr + 6] = 0.0
    mujoco.mj_forward(model, data)
    arms = ArmController(model, data)
    pos, quat, _ = robot.pose()
    arms.reset(pos, quat)

    for idx, side in pairs:
        arms.pick(side, cargo.position(cargo.cargo[idx]))
    reached = {1: False, -1: False}
    attach_step = {1: None, -1: None}
    attach_rel = {}
    attach_yaw = {}
    link_contacts = []
    for step in range(500):
        _control_step(model, data, robot, arms, cargo, np.zeros(3))
        for _, side in pairs:
            if reached[side]:
                continue
            tag = "L" if side == 1 else "R"
            for n1, n2, dist in _arm_box_contacts(model, data, tag):
                # Only the soft cup bellows is allowed to touch the box top.
                if "cup_bellows" not in n1 and "cup_bellows" not in n2:
                    link_contacts.append((step, n1, n2, dist))
            if arms.is_reached(side, 0.006):
                cup = arms.cup_world(side)
                idx = 2 if side == 1 else 5
                box_center = cargo.position(cargo.cargo[idx])
                assert abs(cup[0] - box_center[0]) < 0.015, "cup not over box centre in x"
                assert abs(cup[1] - box_center[1]) < 0.015, "cup not over box centre in y"
                assert abs(cup[2] - box_center[2] - 0.10) < 0.010, "cup did not settle on box top"
                assert arms.grasp_coverage(
                    side, box_center, data.xquat[cargo.cargo[idx].body_id]
                ), "cup rim is not fully inside the box top"
                cargo.attach(cargo.cargo[idx], side)
                arms.carry(side)
                reached[side] = True
                attach_step[side] = step
                wrist_id = model.body(f"arm_{'L' if side == 1 else 'R'}_wrist").id
                attach_rel[side] = _relative_pose(
                    data.xpos[wrist_id], data.xquat[wrist_id],
                    data.xpos[cargo.cargo[idx].body_id], data.xquat[cargo.cargo[idx].body_id])
                attach_yaw[side] = (_yaw(data.xquat[wrist_id]),
                                    _yaw(data.xquat[cargo.cargo[idx].body_id]))
        if all(reached.values()):
            break
    assert all(reached.values()), f"both arms must reach their box top: {attach_step}"
    assert not link_contacts, f"arm link scraped a box during approach: {link_contacts[:6]}"

    for _ in range(220):
        _control_step(model, data, robot, arms, cargo, np.zeros(3))

    base, quat, _ = robot.pose()
    heights = []
    for idx, side in pairs:
        cargo_box = cargo.cargo[idx]
        p = cargo.position(cargo_box)
        heights.append(float(p[2]))
        # The weld is rigid: the box must stay at exactly the relative pose it
        # had when the cup touched it, and therefore rotate with the wrist.
        tag = "L" if side == 1 else "R"
        wrist_id = model.body(f"arm_{tag}_wrist").id
        rel_p, rel_q = _relative_pose(
            data.xpos[wrist_id], data.xquat[wrist_id],
            data.xpos[cargo_box.body_id], data.xquat[cargo_box.body_id])
        rel_p0, rel_q0 = attach_rel[side]
        drift = float(np.linalg.norm(rel_p - rel_p0))
        twist = _angle_between(rel_q, rel_q0)
        assert drift < 0.004 and twist < 2.0, (
            f"carried box #{idx} is not rigidly welded to the cup "
            f"(slip {drift:.4f} m / {twist:.1f} deg)")
        wrist_yaw0, box_yaw0 = attach_yaw[side]
        wrist_yaw = _yaw(data.xquat[wrist_id])
        box_yaw = _yaw(data.xquat[cargo_box.body_id])
        box_turn = (box_yaw - box_yaw0 + 180.0) % 360.0 - 180.0
        wrist_turn = (wrist_yaw - wrist_yaw0 + 180.0) % 360.0 - 180.0
        assert abs(box_turn - wrist_turn) < 3.0, (
            f"carried box #{idx} did not follow the cup yaw "
            f"(box {box_turn:+.1f} deg vs wrist {wrist_turn:+.1f} deg)")
        assert abs(box_turn) > 5.0, (
            f"carried box #{idx} heading was frozen instead of following the cup "
            f"({box_turn:+.1f} deg)")
        box_pose = arms.carried_box_pose(side, quat)[0]
        mount = data.xpos[model.body(f"arm_{tag}_mount").id].copy()
        elbow = data.xpos[model.body(f"arm_{tag}_fore").id].copy()
        wrist = data.xpos[model.body(f"arm_{tag}_wrist").id].copy()
        clearance = min(
            _segment_box_clearance(mount, elbow, box_pose),
            _segment_box_clearance(elbow, wrist, box_pose),
        )
        assert clearance > 0.03, f"arm {tag} intersects its carried box (clearance {clearance:.3f} m)"
    assert min(heights) > 0.48, "suction-carried boxes must sit high above the body"

    # ------------------------------------------------------- stowed clearance
    for side in (1, -1):
        arms.stow(side)
    for _ in range(220):
        _control_step(model, data, robot, arms, cargo, np.zeros(3))
    base, quat, _ = robot.pose()
    ready_cup_z = min(arms.cup_world(side)[2] for side in (1, -1))
    stack_top = 0.001 + 4.0 * CARGO_HALF_SIZE
    assert ready_cup_z > stack_top + 0.08, (
        f"stowed cup at {ready_cup_z:.3f} m is too close to a two-box stack ({stack_top:.3f} m)"
    )

    # The stowed arm must stay compact in the body frame, not hang out like a
    # crane.  Project the cups into base_link and bound the lateral reach.
    lateral = 0.0
    for side in (1, -1):
        local = quat_rotate_inv(quat, arms.cup_world(side) - base)
        lateral = max(lateral, abs(float(local[1])))
    assert lateral < 0.32, f"stowed arm is too wide ({lateral:.3f} m from centreline)"

    # A carried box must still collide with free cargo.  Put two boxes in
    # shallow overlap and verify MuJoCo creates a box-box contact pair.
    held_box = cargo.cargo[3]
    free_box = cargo.cargo[4]
    cargo._collision(held_box, True, held=True)
    cargo._collision(free_box, True)
    for box, xyz in ((held_box, (5.0, 0.0, GROUND_CENTER_Z)),
                     (free_box, (5.18, 0.0, GROUND_CENTER_Z))):
        data.qpos[box.qpos_adr:box.qpos_adr + 3] = xyz
        data.qpos[box.qpos_adr + 3:box.qpos_adr + 7] = [1, 0, 0, 0]
        data.qvel[box.dof_adr:box.dof_adr + 6] = 0.0
    mujoco.mj_forward(model, data)
    held_gid = model.geom(f"block_{held_box.index}_geom").id
    free_gid = model.geom(f"block_{free_box.index}_geom").id
    carried_contact = any(
        {int(c.geom1), int(c.geom2)} == {held_gid, free_gid}
        for c in data.contact[:data.ncon]
    )
    assert carried_contact, "a held box must collide with free cargo"

    print(
        "scene OK: 8 cargo bodies @0.3 kg collide with robot/walls; "
        "8 single-axis arm joints are actuator-driven; "
        f"depth camera saw {camera_boxes} boxes; both arms settle on the "
        f"box top at steps {attach_step}; carry height {min(heights):.3f} m; "
        f"carried box rigidly follows the cup; stowed cup {ready_cup_z:.3f} m above a "
        f"{stack_top:.3f} m stack; lateral reach {lateral:.3f} m"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

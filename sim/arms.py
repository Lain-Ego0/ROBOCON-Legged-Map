"""Joint-space control for the two suction-cup arms.

The arms are real four-joint chains rooted on ``base_link``.  Each joint has a
single hinge axis and a MuJoCo position actuator.  Mission tasks provide a
world-space suction-face target; this module solves a planar two-link IK for
the wrist, commands the four joint targets through a slew limiter, and reads
the actual cup site back from MuJoCo for grasping and cargo attachment.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .config import (
    ARM_CARRY_BOX,
    ARM_CUP_OFFSET,
    ARM_CUP_RADIUS,
    ARM_GRASP_MARGIN,
    ARM_HOVER_HEIGHT,
    ARM_JOINT_RATE,
    ARM_LINK_FORE,
    ARM_LINK_UPPER,
    CARGO_HALF_SIZE,
    ARM_READY_JOINTS,
    ARM_READY_YAW,
    ARM_RETRACT_LIFT,
    ARM_SHOULDER,
)

WORLD_UP = np.array([0.0, 0.0, 1.0])
_EPS = 1e-9


def nearest_angle(angle: float, reference: float) -> float:
    """Return ``angle`` unwrapped to the turn closest to ``reference``.

    IK yaw comes from ``atan2`` and wrist pitch is derived from the joint sum;
    both wrap at +/-pi.  Without unwrapping, a target that crosses the rear
    half-plane makes the yaw joint sweep almost a full turn instead of taking
    the short way round.
    """
    return reference + (angle - reference + math.pi) % (2.0 * math.pi) - math.pi


# --------------------------------------------------------------------- quats
def quat_from_yaw(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)], dtype=np.float64)


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate ``v`` by unit quaternion ``q`` (scalar-first)."""
    qw, qx, qy, qz = q
    xyz = np.array([qx, qy, qz])
    return v + 2.0 * qw * np.cross(xyz, v) + 2.0 * np.cross(xyz, np.cross(xyz, v))


def quat_rotate_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return quat_rotate(np.array([q[0], -q[1], -q[2], -q[3]]), v)


# ----------------------------------------------------------------------- IK
def solve_arm_ik(base_pos: np.ndarray, base_quat: np.ndarray, cup_world: np.ndarray,
                 side: int, limits: np.ndarray | None = None) -> np.ndarray:
    """Return (yaw, shoulder, elbow, wrist) joint angles for a cup target.

    The cup face is the wrist frame -z; the wrist angle keeps it vertical.
    The chain is a yaw joint followed by a planar 2R arm.
    """
    cup_local = quat_rotate_inv(base_quat, np.asarray(cup_world, dtype=np.float64) - base_pos)
    wrist = cup_local + np.array([0.0, 0.0, ARM_CUP_OFFSET])
    shoulder = np.array([ARM_SHOULDER[0], side * ARM_SHOULDER[1], ARM_SHOULDER[2]])
    dx, dy, dz = wrist - shoulder
    yaw = math.atan2(dy, dx)
    radial = math.hypot(dx, dy)
    target_angle = math.atan2(dz, radial)
    reach = ARM_LINK_UPPER + ARM_LINK_FORE - 0.006
    min_reach = abs(ARM_LINK_UPPER - ARM_LINK_FORE) + 0.006
    dist = float(np.hypot(radial, dz))
    dist = max(min_reach, min(reach, dist))
    cos_elbow = (dist * dist - ARM_LINK_UPPER ** 2 - ARM_LINK_FORE ** 2) / (
        2.0 * ARM_LINK_UPPER * ARM_LINK_FORE)
    # Use the elbow-inward branch.  It keeps the forearm above the box for a
    # top grasp, instead of sweeping it through the carried box.
    theta2 = -math.acos(max(-1.0, min(1.0, cos_elbow)))
    phi1 = target_angle - math.atan2(
        ARM_LINK_FORE * math.sin(theta2),
        ARM_LINK_UPPER + ARM_LINK_FORE * math.cos(theta2),
    )
    phi2 = phi1 + theta2
    q1 = -phi1
    q2 = -theta2
    q3 = -(q1 + q2)
    joints = np.array([yaw, q1, q2, q3], dtype=np.float64)
    if limits is not None:
        joints = np.clip(joints, limits[:, 0], limits[:, 1])
    return joints


@dataclass
class ArmState:
    side: int
    tag: str
    joint_ids: tuple[int, int, int, int]
    qpos_adrs: tuple[int, int, int, int]
    dof_adrs: tuple[int, int, int, int]
    actuator_ids: tuple[int, int, int, int]
    cup_site: int
    limits: np.ndarray
    mode: str = "stow"
    target_cup: np.ndarray | None = None
    path: list = field(default_factory=list)
    path_index: int = 0
    retract_elapsed: float = 0.0
    cmd_joints: np.ndarray = field(default_factory=lambda: np.zeros(4))
    target_joints: np.ndarray = field(default_factory=lambda: np.zeros(4))


class ArmController:
    """Four-axis position control per arm with a suction-face target."""

    def __init__(self, model, data):
        import mujoco

        self.mujoco = mujoco
        self.model = model
        self.data = data
        self.arms: dict[int, ArmState] = {}
        ready = np.array([*ARM_READY_JOINTS, -sum(ARM_READY_JOINTS)], dtype=np.float64)
        self.ready_joints = ready
        for side, tag in ((1, "L"), (-1, "R")):
            names = (f"arm_{tag}_yaw", f"arm_{tag}_shoulder", f"arm_{tag}_elbow",
                     f"arm_{tag}_wrist_joint")
            joint_ids = []
            qpos_adrs = []
            dof_adrs = []
            limits = []
            for name in names:
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
                if jid < 0:
                    raise ValueError(f"missing arm joint {name}")
                joint_ids.append(jid)
                qpos_adrs.append(int(model.jnt_qposadr[jid]))
                dof_adrs.append(int(model.jnt_dofadr[jid]))
                limits.append(model.jnt_range[jid].copy())
            actuator_ids = []
            for act in (f"arm_{tag}_yaw", f"arm_{tag}_shoulder", f"arm_{tag}_elbow",
                        f"arm_{tag}_wrist"):
                aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, act)
                if aid < 0:
                    raise ValueError(f"missing arm actuator {act}")
                actuator_ids.append(aid)
            site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"arm_{tag}_cup_site")
            if site < 0:
                raise ValueError(f"missing cup site arm_{tag}_cup_site")
            limits_arr = np.asarray(limits, dtype=np.float64)
            # The ready pose's wrist angle is derived; clamp it into the joint range.
            ready_side = ready.copy()
            ready_side[0] = 0.0
            ready_side[3] = float(np.clip(ready_side[3], limits_arr[3, 0], limits_arr[3, 1]))
            self.arms[side] = ArmState(
                side=side, tag=tag, joint_ids=tuple(joint_ids),
                qpos_adrs=tuple(qpos_adrs), dof_adrs=tuple(dof_adrs),
                actuator_ids=tuple(actuator_ids), cup_site=site,
                limits=limits_arr, cmd_joints=ready_side.copy(),
                target_joints=ready_side.copy(),
            )

    # -------------------------------------------------------------- commands
    def stow(self, side: int) -> None:
        arm = self.arms[side]
        arm.mode = "stow"
        arm.target_cup = None
        arm.path = []
        arm.path_index = 0
        arm.target_joints = self._ready_joints(arm)

    def pick(self, side: int, box_center: np.ndarray | None) -> None:
        if box_center is None:
            return
        self._set_vertical_path(self.arms[side], np.asarray(box_center, dtype=np.float64) + np.array([0.0, 0.0, 0.10]), "pick")

    def place(self, side: int, box_center: np.ndarray | None) -> None:
        if box_center is None:
            return
        self._set_vertical_path(self.arms[side], np.asarray(box_center, dtype=np.float64) + np.array([0.0, 0.0, 0.10]), "place")

    def _set_vertical_path(self, arm: ArmState, final_cup: np.ndarray, mode: str) -> None:
        # Approach the top face from directly above.  This keeps the forearm
        # outside the box instead of sweeping through its side.
        if arm.mode == mode and arm.target_cup is not None and np.linalg.norm(arm.target_cup - final_cup) < 0.02:
            # The box can creep while the arm is descending.  Keep the active
            # path on the measured box centre instead of the pose captured at
            # the start of the reach, otherwise the cup lands beside the top.
            arm.target_cup = final_cup.copy()
            if arm.path:
                arm.path[-1] = final_cup.copy()
                if len(arm.path) > 1:
                    arm.path[0] = final_cup + np.array([0.0, 0.0, ARM_HOVER_HEIGHT])
            return
        arm.mode = mode
        arm.target_cup = final_cup.copy()
        arm.path = [final_cup + np.array([0.0, 0.0, ARM_HOVER_HEIGHT]), final_cup.copy()]
        arm.path_index = 0

    def retract(self, side: int) -> None:
        """落箱后先竖直抬起吸盘，到位后再收拢，避免横向扫落已放好的箱体。"""
        arm = self.arms[side]
        lift = self.cup_world(side) + np.array([0.0, 0.0, ARM_RETRACT_LIFT])
        arm.mode = "retract"
        arm.target_cup = lift
        arm.path = [lift]
        arm.path_index = 0
        arm.retract_elapsed = 0.0

    def carry(self, side: int) -> None:
        arm = self.arms[side]
        arm.mode = "carry"
        arm.target_cup = None
        arm.path = []
        arm.path_index = 0

    # ------------------------------------------------------------------- step
    def step(self, dt: float, base_pos: np.ndarray, base_quat: np.ndarray) -> None:
        for arm in self.arms.values():
            if arm.mode == "retract":
                arm.retract_elapsed += dt
            if arm.mode == "carry":
                local = np.array([ARM_CARRY_BOX[0], arm.side * ARM_CARRY_BOX[1], ARM_CARRY_BOX[2]])
                target_cup = base_pos + quat_rotate(base_quat, local) + np.array([0.0, 0.0, 0.10])
            elif arm.path:
                if arm.path_index < len(arm.path) - 1:
                    hover = arm.path[arm.path_index]
                    if float(np.linalg.norm(self.cup_world(arm.side) - hover)) < 0.055:
                        arm.path_index += 1
                target_cup = arm.path[arm.path_index]
            else:
                target_cup = arm.target_cup
            if target_cup is None:
                desired = self._ready_joints(arm)
            else:
                desired = solve_arm_ik(base_pos, base_quat, target_cup, arm.side, arm.limits)
            if arm.mode == "retract" and arm.target_cup is not None:
                # A stacked box can put the nominal lift just outside the
                # compact arm's workspace.  Do not let the arm chase an
                # unreachable world point while the robot starts driving:
                # finish the vertical lift, then switch to the base-relative
                # stow pose after a bounded time even if the last 4 cm failed.
                reached_lift = float(np.linalg.norm(
                    self.cup_world(arm.side) - arm.target_cup)) < 0.04
                if reached_lift or arm.retract_elapsed > 0.75:
                    arm.mode = "stow"
                    arm.path = []
                    arm.target_cup = None
                    desired = self._ready_joints(arm)
            # Take the short way round for the two revolute angles that can
            # wrap (yaw and the derived wrist pitch) before clipping to limits.
            desired[0] = nearest_angle(float(desired[0]), float(arm.cmd_joints[0]))
            desired[3] = nearest_angle(float(desired[3]), float(arm.cmd_joints[3]))
            desired = np.clip(desired, arm.limits[:, 0], arm.limits[:, 1])
            max_step = ARM_JOINT_RATE * dt
            delta = np.clip(desired - arm.cmd_joints, -max_step, max_step)
            arm.cmd_joints += delta
            arm.target_joints = desired
            for adr, value in zip(arm.actuator_ids, arm.cmd_joints):
                self.data.ctrl[adr] = value

    def _ready_joints(self, arm: ArmState) -> np.ndarray:
        # Raised and splayed slightly outwards: the cups park above the body
        # and above a two-box stack instead of hanging beside the legs.
        joints = self.ready_joints.copy()
        joints[0] = ARM_READY_YAW * arm.side
        return np.clip(joints, arm.limits[:, 0], arm.limits[:, 1])

    # ------------------------------------------------------------- coverage
    def grasp_coverage(self, side: int, box_center: np.ndarray,
                       box_quat: np.ndarray | None = None,
                       half: float = CARGO_HALF_SIZE) -> bool:
        """Return True when the whole cup rim is inside the box top face.

        The suction cup is smaller than the 200 mm box, so "cover the box"
        means the cup face is fully on the top surface, not overhanging an
        edge.  The box pose is used only as a physical contact check.
        """
        cup = self.cup_world(side)
        offset = np.asarray(cup, dtype=np.float64) - np.asarray(box_center, dtype=np.float64)
        if box_quat is not None:
            offset = quat_rotate_inv(np.asarray(box_quat, dtype=np.float64), offset)
        limit = float(half) - ARM_CUP_RADIUS - ARM_GRASP_MARGIN
        return (
            abs(float(offset[0])) <= limit
            and abs(float(offset[1])) <= limit
            and abs(float(offset[2]) - float(half)) <= 0.012
        )

    # ------------------------------------------------------------- accessors
    def cup_world(self, side: int) -> np.ndarray:
        return self.data.site_xpos[self.arms[side].cup_site].copy()

    def joints(self, side: int) -> np.ndarray:
        return self.arms[side].cmd_joints.copy()

    def is_reached(self, side: int, tolerance: float = 0.06) -> bool:
        arm = self.arms[side]
        if arm.target_cup is None:
            return False
        if arm.path and arm.path_index < len(arm.path) - 1:
            return False
        return float(np.linalg.norm(self.cup_world(side) - arm.target_cup)) < tolerance

    def carried_box_pose(self, side: int, base_quat: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Command pose of the box hanging under one cup.

        The weld is rigid, so the box now follows the cup's yaw instead of the
        base yaw.  The centre is taken half a box below the cup face along the
        wrist axis (identical to a world-vertical cup, correct when the wrist
        tilts during a fast swing), and the heading is the wrist heading, not
        the base heading.  ``base_quat`` is kept for call-site compatibility.
        """
        arm = self.arms[side]
        rotation = self.data.site_xmat[arm.cup_site].reshape(3, 3)
        origin = self.data.site_xpos[arm.cup_site].copy()
        axis = rotation[:, 2].copy()
        pos = origin - axis * CARGO_HALF_SIZE
        forward = rotation[:, 0]
        yaw = math.atan2(forward[1], forward[0])
        return pos, quat_from_yaw(yaw)

    def reset(self, base_pos: np.ndarray, base_quat: np.ndarray) -> None:
        for side, arm in self.arms.items():
            joints = self._ready_joints(arm)
            for qa, qd, value in zip(arm.qpos_adrs, arm.dof_adrs, joints):
                self.data.qpos[qa] = value
                self.data.qvel[qd] = 0.0
            for aid, value in zip(arm.actuator_ids, joints):
                self.data.ctrl[aid] = value
            arm.cmd_joints = joints.copy()
            arm.target_joints = joints.copy()
            arm.mode = "stow"
            arm.target_cup = None
            arm.path = []
            arm.path_index = 0
            arm.retract_elapsed = 0.0
        self.mujoco.mj_forward(self.model, self.data)

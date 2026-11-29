"""Rule-book cargo boxes and dual suction-arm manipulation bookkeeping."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import (
    CARGO_HALF_SIZE,
    CARGO_MASS,
    CATEGORIES,
    HOME,
    STORAGE,
)

CARGO_Z = CARGO_HALF_SIZE + 0.001
STACK_PITCH = 2.0 * CARGO_HALF_SIZE


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dtype=np.float64)


def quat_rotate_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = q
    xyz = np.array([qx, qy, qz])
    # inverse rotation = conjugate quaternion
    return v - 2.0 * qw * np.cross(xyz, v) + 2.0 * np.cross(xyz, np.cross(xyz, v))



@dataclass
class Cargo:
    index: int
    category: str
    initial: tuple[float, float, float]
    body_id: int
    geom_id: int
    joint_id: int
    qpos_adr: int
    dof_adr: int
    side: int = 0                 # +1 left arm, -1 right arm, 0 free
    storage_departed: bool = False
    deposited_zone: str | None = None
    deposited_full: bool = False
    stack_upper: bool = False
    held_quat: np.ndarray | None = None  # world orientation frozen at grasp


class CargoManager:
    """Owns the eight 200 mm cargo boxes and their hand-off states.

    Boxes are real dynamic bodies: the rule-book mass is 0.3 kg, and the
    collision masks let them collide with the robot, the field walls, the
    floor and each other.  While a suction cup holds a box it follows the cup
    kinematically; its collision stays active against other cargo, the floor
    and walls; it is not made collision-free while held.  Releasing simply
    clears the weld and restores the same normal collision set.
    """

    def __init__(self, model, data):
        import mujoco

        self.mujoco = mujoco
        self.model = model
        self.data = data
        self.cargo: list[Cargo] = []
        self.grasp_eq: dict[tuple[int, int], int] = {}
        self.wrist_body: dict[int, int] = {}
        self.grasp_active: dict[int, int] = {}
        for i, (x, y, category) in enumerate(STORAGE):
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"block_{i}")
            geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"block_{i}_geom")
            joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"block_{i}_joint")
            self.cargo.append(Cargo(
                index=i, category=category, initial=(x, y, CARGO_Z),
                body_id=body, geom_id=geom, joint_id=joint,
                qpos_adr=int(model.jnt_qposadr[joint]),
                dof_adr=int(model.jnt_dofadr[joint]),
            ))
        self.base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.mass = float(CARGO_MASS)
        for side, tag in ((1, "L"), (-1, "R")):
            self.wrist_body[side] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"arm_{tag}_wrist")
            for cargo in self.cargo:
                eq = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, f"grasp_{tag}_{cargo.index}")
                if eq < 0:
                    raise ValueError(f"missing grasp weld grasp_{tag}_{cargo.index}")
                self.grasp_eq[(side, cargo.index)] = eq
        self.reset()

    # ------------------------------------------------------------------ state
    @property
    def carried(self) -> list[Cargo]:
        return [c for c in self.cargo if c.side != 0]

    @property
    def carried_count(self) -> int:
        return sum(1 for c in self.cargo if c.side != 0)

    def side_available(self, side: int) -> bool:
        return not any(c.side == side for c in self.cargo)

    def free_side(self) -> int:
        for side in (1, -1):
            if self.side_available(side):
                return side
        return 0

    def position(self, c: Cargo) -> np.ndarray:
        return self.data.xpos[c.body_id].copy()

    def category_remaining(self, category: str | None = None) -> list[Cargo]:
        out = []
        for c in self.cargo:
            if c.side == 0 and not c.deposited_zone:
                if category is None or c.category == category:
                    out.append(c)
        return out

    def carried_of(self, category: str) -> list[Cargo]:
        return [c for c in self.cargo if c.side != 0 and c.category == category]

    # ------------------------------------------------------------------ reset
    def reset(self) -> None:
        for eq in self.grasp_eq.values():
            self.data.eq_active[eq] = 0
        for c in self.cargo:
            self._collision(c, True)
            c.side = 0
            c.storage_departed = False
            c.deposited_zone = None
            c.deposited_full = False
            c.stack_upper = False
            c.held_quat = None
            self.data.qpos[c.qpos_adr:c.qpos_adr + 3] = c.initial
            self.data.qpos[c.qpos_adr + 3:c.qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qvel[c.dof_adr:c.dof_adr + 6] = 0.0
        self.mujoco.mj_forward(self.model, self.data)

    def set_layout(self, positions: list[tuple[float, float]]) -> None:
        """Apply a confirmed pre-mission layout while preserving box classes."""
        if len(positions) != len(self.cargo):
            raise ValueError("layout must contain one position per cargo box")
        for cargo, (x, y) in zip(self.cargo, positions):
            cargo.initial = (float(x), float(y), CARGO_Z)
        self.reset()

    def _collision(self, c: Cargo, enabled: bool, held: bool = False) -> None:
        """Set cargo collision masks.

        Free and released boxes use the normal mask: field/walls (1), robot
        (2), cargo (4) and arm (8).  A box held by the suction cup gets a
        dedicated bit (64) and collides with the field, robot, other cargo and
        arm links, but not with the cup itself (32).  The cup-to-box contact is
        the suction grasp and is represented by the weld; excluding only that
        interface keeps the weld from fighting a penetrating contact while the
        box remains a normal physical body against everything else.
        """
        if not enabled:
            self.model.geom_contype[c.geom_id] = 0
            self.model.geom_conaffinity[c.geom_id] = 0
        elif held:
            self.model.geom_contype[c.geom_id] = 64
            self.model.geom_conaffinity[c.geom_id] = 1 | 2 | 4 | 8 | 64
        else:
            self.model.geom_contype[c.geom_id] = 5
            self.model.geom_conaffinity[c.geom_id] = 15
        self.model.geom_group[c.geom_id] = 0 if enabled else 2

    # ------------------------------------------------------------------ arms
    def attach(self, cargo: Cargo, side: int) -> None:
        """Weld the box to the actual cup pose without moving or snapping it."""
        if cargo.side != 0 or not self.side_available(side):
            raise ValueError("cargo/arm is already occupied")
        eq = self.grasp_eq[(side, cargo.index)]
        wrist = self.wrist_body[side]
        p1 = np.asarray(self.data.xpos[wrist], dtype=np.float64)
        q1 = np.asarray(self.data.xquat[wrist], dtype=np.float64)
        p2 = np.asarray(self.data.xpos[cargo.body_id], dtype=np.float64)
        q2 = np.asarray(self.data.xquat[cargo.body_id], dtype=np.float64)
        rel_p = quat_rotate_inv(q1, p2 - p1)
        rel_q = quat_mul(quat_conj(q1), q2)
        self.model.eq_data[eq, 0:3] = 0.0
        self.model.eq_data[eq, 3:6] = rel_p
        self.model.eq_data[eq, 6:10] = rel_q
        self.model.eq_data[eq, 10] = 1.0
        self.model.eq_data[eq, 11] = 0.0
        self.data.eq_active[eq] = 1
        cargo.storage_departed = True
        cargo.side = side
        cargo.held_quat = np.asarray(q2, dtype=np.float64).copy()
        self.grasp_active[cargo.index] = eq
        # The weld carries the box.  The box still collides with the robot,
        # arm links, other cargo, floor and walls; only the suction cup itself
        # is excluded because that contact is the grasp represented by the weld.
        self._collision(cargo, True, held=True)

    def sync_grasp_orientation(self) -> None:
        """Hold the box's world heading while the arm yaw joint swings.

        The four-joint chain has no wrist-yaw axis, so moving from the pick pose
        (arm yaw about 23 deg) to the carry pose (about 43 deg) rotates a rigidly
        welded box by the same angle.  That is the "unreasonable spin" seen in
        the viewer.  A bellows suction cup can swivel on the box top, so we keep
        the weld's translational offset untouched and refresh only its rotational
        offset each physics step: the box still follows the cup exactly, but
        stays upright at the heading it had when it was grasped.
        """
        for cargo in self.cargo:
            if cargo.side == 0 or cargo.held_quat is None:
                continue
            eq = self.grasp_active.get(cargo.index)
            if eq is None:
                continue
            body = self.wrist_body[cargo.side]
            q_wrist = np.asarray(self.data.xquat[body], dtype=np.float64)
            rel = quat_mul(quat_conj(q_wrist), cargo.held_quat)
            norm = float(np.linalg.norm(rel))
            if norm > 1e-9:
                self.model.eq_data[eq, 6:10] = rel / norm

    # --------------------------------------------------------------- delivery
    def zone_level(self, category: str) -> int:
        """Number of already settled boxes in a home zone (0 or 1 for scoring)."""
        cx, cy = HOME[category]
        level = 0
        for c in self.cargo:
            if c.side != 0 or c.category != category:
                continue
            p = self.position(c)
            if math.hypot(p[0] - cx, p[1] - cy) < 0.30 and p[2] < 0.24:
                level += 1
        return min(level, 1)

    def release(self, category: str, side: int) -> Cargo | None:
        """Release the weld at the box's current pose and let physics settle it."""
        carried = [c for c in self.cargo if c.side == side and c.category == category]
        if not carried:
            return None
        cargo = carried[0]
        eq = self.grasp_active.pop(cargo.index, self.grasp_eq[(side, cargo.index)])
        self.data.eq_active[eq] = 0
        # A released box is a normal physical body: the robot, arms, other
        # boxes, floor and walls all interact with it again.
        self._collision(cargo, True)
        self.data.qvel[cargo.dof_adr:cargo.dof_adr + 6] = 0.0
        cargo.side = 0
        cargo.held_quat = None
        cargo.deposited_zone = category
        cargo.deposited_full = True
        cargo.stack_upper = bool(self.position(cargo)[2] > 0.22)
        return cargo

    # --------------------------------------------------------------- telemetry
    def snapshot(self) -> list[dict]:
        out = []
        for c in self.cargo:
            p = self.position(c)
            if c.side != 0:
                status = "carried"
            elif c.deposited_zone:
                status = "stack" if c.stack_upper else "home"
            elif math.hypot(p[0] - c.initial[0], p[1] - c.initial[1]) > 0.16:
                status = "loose"
            else:
                status = "storage"
            out.append({
                "id": c.index,
                "category": c.category,
                "status": status,
                "side": c.side,
                "pos": [round(float(v), 3) for v in p],
                "storage_departed": c.storage_departed,
                "mass": self.mass,
            })
        return out

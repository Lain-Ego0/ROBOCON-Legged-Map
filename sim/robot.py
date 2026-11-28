"""S-Dog SuperMimic flat policy, observation assembly, and PD actuation.

The checkpoint is the ONNX export of a blind velocity-tracking actor trained
with the SuperMimic recipe: 47 observation terms per frame, five-frame history,
mixture-of-experts history encoder.  Observation layout, command frame and
action scaling follow the training task configuration.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import numpy as np

JOINT_NAMES = [
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
]
STAND = np.array([-0.1, -0.9, 1.8, 0.1, 0.9, -1.8, 0.1, -0.9, 1.8, -0.1, 0.9, -1.8], dtype=np.float32)
# Training action scales: 0.25 rad for hips, 0.5 rad for thighs and calves.
JOINT_ACTION_SCALE = np.array([0.25, 0.5, 0.5] * 4, dtype=np.float32)
KP = 25.0
KD = 0.5
EFFORT_LIMIT = 17.0
FULL_TORQUE_SPEED = 20.944
MAX_JOINT_SPEED = 42.935
CONTROL_DT = 0.02
SIM_DT = 0.002
DECIMATION = 10

# Blind observation layout: angular velocity, projected gravity, joint offset,
# joint velocity, previous action, velocity command, gait phase.
HISTORY_LENGTH = 5
OBS_DIM = 47
GAIT_PERIOD = 0.6
GAIT_STEPS = int(round(GAIT_PERIOD / CONTROL_DT))
MOVING_COMMAND_THRESHOLD = 0.1


def quat_to_yaw(q: np.ndarray) -> float:
    qw, qx, qy, qz = q
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = q
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
        [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
        [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
    ])


def projected_gravity(q: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = q
    return np.array([
        2.0 * (-qz * qx + qw * qy),
        -2.0 * (qz * qy + qw * qx),
        1.0 - 2.0 * (qw * qw + qz * qz),
    ], dtype=np.float32)


def velocity_body(qvel: np.ndarray, quat: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = quat
    xyz = np.array([qx, qy, qz], dtype=np.float32)
    v = np.asarray(qvel[:3], dtype=np.float32)
    return v * (2.0 * qw * qw - 1.0) - 2.0 * qw * np.cross(xyz, v) + 2.0 * xyz * np.dot(xyz, v)


def pd_control(target: np.ndarray, position: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """Position PD with the RS02 torque-speed envelope used by sim2sim."""
    effort = KP * (target - position) - KD * velocity
    same_direction = velocity * effort > 0.0
    maximum = np.where(same_direction, EFFORT_LIMIT, EFFORT_LIMIT)
    ramp = maximum * (1.0 - (np.abs(velocity) - FULL_TORQUE_SPEED) / (MAX_JOINT_SPEED - FULL_TORQUE_SPEED))
    maximum = np.where(np.abs(velocity) < FULL_TORQUE_SPEED, maximum, np.maximum(ramp, 0.0))
    return np.clip(effort, -maximum, maximum)


class SdogPolicy:
    """Sim2sim driver for the bundled SuperMimic flat-terrain velocity policy."""

    def __init__(self, model, data, policy_path: Path):
        import mujoco
        import onnxruntime as ort

        self.mujoco = mujoco
        self.model = model
        self.data = data
        self.session = ort.InferenceSession(str(policy_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.root_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "root")
        self.qpos_adr = int(model.jnt_qposadr[self.root_joint])
        self.dof_adr = int(model.jnt_dofadr[self.root_joint])
        self.base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.joint_ids = []
        self.actuator_ids = []
        for name in JOINT_NAMES:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name.removesuffix("_joint"))
            if jid < 0 or aid < 0:
                raise ValueError(f"missing S-Dog joint/actuator {name}")
            self.joint_ids.append(jid)
            self.actuator_ids.append(aid)
        self.joint_ids = np.asarray(self.joint_ids, dtype=np.int32)
        self.actuator_ids = np.asarray(self.actuator_ids, dtype=np.int32)
        self.qpos_ids = np.asarray([model.jnt_qposadr[j] for j in self.joint_ids], dtype=np.int32)
        self.qvel_ids = np.asarray([model.jnt_dofadr[j] for j in self.joint_ids], dtype=np.int32)
        self.action = np.zeros(12, dtype=np.float32)
        self.history: np.ndarray | None = None
        self.step_index = 0
        self.belly_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.default = STAND.copy()
        self._last_yaw = None

    def reset(self, spawn: tuple[float, float, float], yaw: float = 0.0) -> None:
        data = self.data
        data.qpos[:] = 0.0
        data.qvel[:] = 0.0
        data.ctrl[:] = 0.0
        data.qpos[self.qpos_adr:self.qpos_adr + 7] = [
            spawn[0], spawn[1], spawn[2],
            math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0),
        ]
        data.qpos[self.qpos_ids] = self.default
        self.action[:] = 0.0
        self.history = None
        self.step_index = 0
        self._last_yaw = None
        self.mujoco.mj_forward(self.model, data)

    def observe(self, command: np.ndarray) -> np.ndarray:
        """Current blind frame; the gait clock advances once per control step."""
        data = self.data
        observation = np.zeros(OBS_DIM, dtype=np.float32)
        observation[0:3] = data.qvel[self.dof_adr + 3:self.dof_adr + 6]
        observation[3:6] = projected_gravity(data.qpos[self.qpos_adr + 3:self.qpos_adr + 7])
        observation[6:18] = data.qpos[self.qpos_ids] - self.default
        observation[18:30] = data.qvel[self.qvel_ids]
        observation[30:42] = self.action
        observation[42:45] = command
        phase = 2.0 * math.pi * (self.step_index % GAIT_STEPS) / GAIT_STEPS
        moving = float(np.linalg.norm(command[:2]) + abs(float(command[2])) > MOVING_COMMAND_THRESHOLD)
        observation[45] = math.sin(phase) * moving
        observation[46] = math.cos(phase) * moving
        return observation

    def infer_step(
        self,
        command: np.ndarray,
        pre_step: Callable[[], None] | None = None,
        post_step: Callable[[], None] | None = None,
    ) -> None:
        data = self.data
        command = np.asarray(command, dtype=np.float32)
        observation = self.observe(command)
        if self.history is None:
            self.history = np.tile(observation, (HISTORY_LENGTH, 1))
        else:
            self.history = np.concatenate((self.history[1:], observation[None]), axis=0)
        outputs = self.session.run(None, {self.input_name: self.history.reshape(1, -1)})
        action = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        if action.shape != (12,) or not np.all(np.isfinite(action)):
            raise RuntimeError("policy returned an invalid action")
        self.action = action
        target = self.default + JOINT_ACTION_SCALE * self.action
        for _ in range(DECIMATION):
            if pre_step is not None:
                pre_step()
            effort = pd_control(target, data.qpos[self.qpos_ids], data.qvel[self.qvel_ids])
            data.ctrl[self.actuator_ids] = effort
            self.mujoco.mj_step(self.model, data)
            if post_step is not None:
                post_step()
        self.step_index += 1

    def pose(self) -> tuple[np.ndarray, np.ndarray, float]:
        data = self.data
        pos = data.qpos[self.qpos_adr:self.qpos_adr + 3].copy()
        quat = data.qpos[self.qpos_adr + 3:self.qpos_adr + 7].copy()
        return pos, quat, quat_to_yaw(quat)

    def body_velocity(self) -> np.ndarray:
        pos, quat, _ = self.pose()
        return velocity_body(self.data.qvel[self.dof_adr:self.dof_adr + 3], quat)

    def world_velocity(self) -> np.ndarray:
        return self.data.qvel[self.dof_adr:self.dof_adr + 3].copy()

    def yaw_rate(self) -> float:
        return float(self.data.qvel[self.dof_adr + 5])

    def yaw_rate_world(self) -> float:
        """Yaw rate from the IMU attitude, valid under roll/pitch motion."""
        _, _, yaw = self.pose()
        if self._last_yaw is None:
            self._last_yaw = yaw
            return 0.0
        dyaw = (yaw - self._last_yaw + math.pi) % (2 * math.pi) - math.pi
        self._last_yaw = yaw
        return float(dyaw / CONTROL_DT)

    def fallen(self) -> bool:
        pos, quat, _ = self.pose()
        return bool(pos[2] < 0.12 or abs(projected_gravity(quat)[2]) < 0.45)

    def tilt(self) -> float:
        _, quat, _ = self.pose()
        return float(math.degrees(math.acos(np.clip(abs(projected_gravity(quat)[2]), -1.0, 1.0))))

    def base_forward(self) -> np.ndarray:
        _, quat, yaw = self.pose()
        return np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)

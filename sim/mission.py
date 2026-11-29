"""Block-logistics decision tree, task state machines, and rule-book scoring."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .config import (
    ARM_PICK_SIDE_OFFSET, ARM_PICK_STAND_OFFSET, ARM_PLACE_SIDE_OFFSET,
    ARM_PLACE_STAND_OFFSET, ARM_REACH_TOLERANCE, CARRY_LIMIT, CATEGORIES,
    CATEGORY_ZH, HOME, MISSION_SECONDS, PENALTY_WRONG_ZONE, SCORE_BAR,
    SCORE_HOME_FULL, SCORE_HOME_PARTIAL, SCORE_STACK, SCORE_STORAGE,
    START_LOGISTICS, TREE,
)
from .planning import OccupancyGrid, PathFollower, PathPlan


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _pose_dict(p):
    return {"x": round(float(p[0]), 3), "y": round(float(p[1]), 3), "yaw": round(float(p[2]), 3)}


class RuleScoring:
    def __init__(self):
        self.bar_crossed = False

    def reset(self):
        self.bar_crossed = False

    def evaluate(self, cargo, robot_z: float = 0.0):
        items = []
        total = 0.0
        zones = {c: [] for c in CATEGORIES}
        for c in cargo.cargo:
            p = cargo.position(c)
            if c.side != 0:
                continue
            for cat, (zx, zy) in HOME.items():
                if abs(p[0] - zx) < 0.30 and abs(p[1] - zy) < 0.30:
                    zones[cat].append((c, p))
                    break
        for c in cargo.cargo:
            p = cargo.position(c)
            storage = SCORE_STORAGE if (c.storage_departed or math.hypot(p[0] - c.initial[0], p[1] - c.initial[1]) > 0.16) else 0
            home = 0
            stack = 0
            penalty = 0
            zone = None
            for cat, (zx, zy) in HOME.items():
                if abs(p[0] - zx) < 0.27 and abs(p[1] - zy) < 0.27:
                    zone = cat
                    break
            if c.side == 0 and zone is not None:
                zx, zy = HOME[zone]
                if zone == c.category:
                    dx, dy = abs(p[0] - zx), abs(p[1] - zy)
                    if p[2] > 0.22:
                        below = [o for o, op in zones[zone] if o is not c and o.category == c.category and op[2] < 0.22 and math.hypot(op[0] - p[0], op[1] - p[1]) < 0.16]
                        if below:
                            stack = SCORE_STACK
                    elif dx <= 0.055 and dy <= 0.055:
                        home = SCORE_HOME_FULL
                    elif dx < 0.25 and dy < 0.25:
                        home = SCORE_HOME_PARTIAL
                else:
                    penalty = PENALTY_WRONG_ZONE
            points = storage + home + stack - penalty
            total += points
            items.append({
                "id": c.index, "category": c.category, "storage": storage,
                "home": home, "stack": stack, "penalty": penalty,
                "points": points, "zone": zone,
            })
        bar = SCORE_BAR if self.bar_crossed else 0
        total += bar
        return {
            "total": int(round(total)),
            "battle": int(round(total)),
            "bar": bar,
            "items": items,
            "max": 1900,
        }


@dataclass
class TaskState:
    name: str
    state: str = "idle"
    target: int | None = None
    side: int = 0
    direction: int = 1
    approach: tuple[float, float] | None = None
    points: list[tuple[float, float]] = field(default_factory=list)
    elapsed: float = 0.0
    timeout: float = 14.0
    note: str = ""
    started: bool = False


class PickTask:
    """Approach a box, let one virtual arm reach it, grip and lift it high."""

    def __init__(self, mission, cargo_id: int):
        self.m = mission
        self.cargo = mission.cargo.cargo[cargo_id]
        self.t = TaskState("pick", target=cargo_id, timeout=26.0)
        self.follower = PathFollower()
        self.phase_elapsed = 0.0
        self.replans = 0
        self.side = 1
        self.box_center = None
        self._dbg_t = -10.0
        self._compute_approach()

    # --------------------------------------------------------------- approach
    def _compute_approach(self):
        p = self.m.cargo.position(self.cargo)
        # Approach from the field-centre flank: box on the left if it is in the
        # northern half, on the right if it is in the southern half.
        self.side = 1 if p[1] > 0.0 else -1
        goal_x = p[0] - ARM_PICK_STAND_OFFSET
        goal_y = p[1] - self.side * ARM_PICK_SIDE_OFFSET
        goal_x = float(np.clip(goal_x, 8.30, 13.72))
        goal_y = float(np.clip(goal_y, -1.86, 1.86))
        self.t.approach = (goal_x, goal_y)
        obstacles = [
            (self.m.cargo.position(o)[0], self.m.cargo.position(o)[1], 0.15)
            for o in self.m.cargo.cargo
            if o.side == 0 and o.index != self.cargo.index
        ]
        plan = self.m.grid.plan(self.m.pose[:2], self.t.approach, obstacles)
        self.t.points = plan.points
        self.follower.set(plan)
        if not plan.ok:
            self.t.state = "failed"
            self.t.note = "取箱点无可行路径"

    def _replan(self):
        self.replans += 1
        obstacles = [
            (self.m.cargo.position(o)[0], self.m.cargo.position(o)[1], 0.15)
            for o in self.m.cargo.cargo
            if o.side == 0 and o.index != self.cargo.index
        ]
        plan = self.m.grid.plan(
            self.m.pose[:2], self.t.approach, obstacles,
            clear_start=True, extra_clearance=self.replans)
        self.t.points = plan.points
        self.follower.set(plan)
        if not plan.ok:
            self.t.state = "failed"
            self.t.note = "取箱点无可行绕行路径"

    # -------------------------------------------------------------------- tick
    def tick(self, dt: float) -> np.ndarray:
        self.t.elapsed += dt
        if self.cargo.side != 0:
            self.t.state = "done"
            return np.zeros(3, dtype=np.float32)
        if self.t.elapsed > self.t.timeout:
            self.t.state = "failed"
            self.t.note = "取箱超时"
            return np.zeros(3, dtype=np.float32)
        if self.t.state == "failed":
            return np.zeros(3, dtype=np.float32)
        if self.t.state == "idle":
            self.t.state = "approach"
            self.t.note = "前往箱体前方取货位"
            self.m.log(
                f"取箱 #{self.cargo.index} 接近点 {self.t.approach} · 机械臂侧 {self.side}",
                "info")
        if self.t.state == "approach":
            if self.t.elapsed - self._dbg_t > 4.0:
                self._dbg_t = self.t.elapsed
                self.m.log(
                    f"接近 #{self.cargo.index}: pos ({self.m.pose[0]:.2f},{self.m.pose[1]:.2f}) "
                    f"目标 {self.t.approach}", "info")
            cmd, target, remain = self.follower.command(
                self.m.pose, lookahead=0.62, speed=0.50, fine_distance=0.46, dt=dt)
            if self.follower.stuck:
                if self.replans >= 2:
                    self.t.state = "failed"
                    self.t.note = "路径受阻，重规划失败"
                    return np.zeros(3, dtype=np.float32)
                self._replan()
                self.m.log(f"取箱 #{self.cargo.index} 路径停滞 · 扩大避障重规划 {self.replans}/2", "warn")
                return np.zeros(3, dtype=np.float32)
            if remain < 0.30:
                self.t.state = "final"
                self.phase_elapsed = 0.0
                self.t.note = "末端低速贴近取货位"
            return cmd
        if self.t.state == "final":
            dx = self.t.approach[0] - self.m.pose[0]
            dy = self.t.approach[1] - self.m.pose[1]
            yaw = self.m.pose[2]
            ex = math.cos(yaw) * dx + math.sin(yaw) * dy
            ey = -math.sin(yaw) * dx + math.cos(yaw) * dy
            self.phase_elapsed += dt
            cmd = np.array([
                float(np.clip(1.15 * ex, -0.20, 0.20)),
                float(np.clip(1.15 * ey, -0.20, 0.20)),
                float(np.clip(-1.6 * yaw, -0.35, 0.35)),
            ], dtype=np.float32)
            if math.hypot(dx, dy) < 0.07 or self.phase_elapsed > 2.2:
                self.t.state = "align"
                self.t.note = "对准取货方向"
                self.phase_elapsed = 0.0
                self.m.log(
                    f"到达接近点 #{self.cargo.index} ({self.m.pose[0]:.2f},{self.m.pose[1]:.2f})",
                    "info")
            return cmd
        if self.t.state == "align":
            err = _wrap(0.0 - self.m.pose[2])
            self.phase_elapsed += dt
            cmd = np.array([0.0, 0.0, float(np.clip(3.0 * err, -1.0, 1.0))], dtype=np.float32)
            if abs(err) < 0.10 or self.phase_elapsed > 1.8:
                self.t.state = "reach"
                self.phase_elapsed = 0.0
                self.box_center = self.m.cargo.position(self.cargo)
                self.m.arms.pick(self.side, self.box_center)
                self.t.note = "机械臂伸出 · 吸盘对位箱顶"
                self.m.log(f"机械臂伸出 · 吸盘对位 #{self.cargo.index}", "info")
            return cmd
        if self.t.state == "reach":
            self.phase_elapsed += dt
            self.box_center = self.m.cargo.position(self.cargo)
            self.m.arms.pick(self.side, self.box_center)
            if self.m.arms.is_reached(self.side, ARM_REACH_TOLERANCE):
                self.m.cargo.attach(self.cargo, self.side)
                self.m.arms.carry(self.side)
                self.t.state = "lift"
                self.phase_elapsed = 0.0
                self.t.note = "吸盘吸附 · 举升到高位"
                self.m.log(
                    f"吸盘吸附 #{self.cargo.index} · 举升到高位",
                    "pickup")
            elif self.phase_elapsed > 3.4:
                self.t.state = "failed"
                self.t.note = "吸盘未到达箱顶"
                self.m.log(f"吸盘取箱失败 #{self.cargo.index} · 超出工作空间", "warn")
            return np.zeros(3, dtype=np.float32)
        if self.t.state == "lift":
            self.phase_elapsed += dt
            self.m.arms.carry(self.side)
            if self.phase_elapsed > 0.40:
                self.t.state = "done"
            return np.zeros(3, dtype=np.float32)
        return np.zeros(3, dtype=np.float32)

    @property
    def done(self):
        return self.t.state in ("done", "failed")


class DeliverTask:
    """Lower one box per arm into the matching home zone, then stack if needed."""

    def __init__(self, mission, category: str):
        self.m = mission
        self.category = category
        self.t = TaskState("deliver", timeout=30.0)
        self.follower = PathFollower()
        self.phase_elapsed = 0.0
        self.replans = 0
        self.side = 0
        self.placed = 0
        self.target_level = 0
        zx, zy = HOME[category]
        self.zone = (zx, zy)
        self.target_xy = (zx, zy)
        self._begin_side(self._next_side())

    def _carried(self):
        return self.m.cargo.carried_of(self.category)

    def _next_side(self) -> int:
        remaining = self._carried()
        if not remaining:
            return 0
        # Alternate flanks so both arms can place in the same zone.
        return remaining[0].side

    def _begin_side(self, side: int):
        self.side = side
        if side == 0:
            self.t.state = "done"
            return
        zx, zy = self.zone
        goal = (zx - ARM_PLACE_STAND_OFFSET, zy - side * ARM_PLACE_SIDE_OFFSET)
        self.t.approach = (float(goal[0]), float(goal[1]))
        obstacles = [
            (self.m.cargo.position(o)[0], self.m.cargo.position(o)[1], 0.16)
            for o in self.m.cargo.cargo if o.side == 0
        ]
        plan = self.m.grid.plan(self.m.pose[:2], self.t.approach, obstacles, clear_goal=True)
        self.t.points = plan.points
        self.follower.set(plan)
        self.target_level = max(self.placed, self.m.cargo.zone_level(self.category))
        if not plan.ok:
            self.t.state = "failed"
            self.t.note = "归位区无可行路径"

    def _replan(self):
        self.replans += 1
        obstacles = [
            (self.m.cargo.position(o)[0], self.m.cargo.position(o)[1], 0.16)
            for o in self.m.cargo.cargo if o.side == 0
        ]
        plan = self.m.grid.plan(
            self.m.pose[:2], self.t.approach, obstacles,
            clear_start=True, clear_goal=True, extra_clearance=self.replans)
        self.t.points = plan.points
        self.follower.set(plan)
        if not plan.ok:
            self.t.state = "failed"
            self.t.note = "归位区无可行绕行路径"

    def _stack_target_xy(self):
        """Place a stacked box on the actual lower box, not the nominal centre."""
        if self.target_level <= 0:
            return self.zone
        candidates = []
        for c in self.m.cargo.cargo:
            if c.side != 0 or c.category != self.category:
                continue
            p = self.m.cargo.position(c)
            if p[2] < 0.24 and math.hypot(p[0] - self.zone[0], p[1] - self.zone[1]) < 0.30:
                candidates.append(p)
        if not candidates:
            return self.zone
        p = max(candidates, key=lambda q: q[2])
        return (float(p[0]), float(p[1]))

    def tick(self, dt: float) -> np.ndarray:
        self.t.elapsed += dt
        if self.m.cargo.carried_count == 0:
            self.t.state = "done"
            return np.zeros(3, dtype=np.float32)
        if self.t.elapsed > self.t.timeout:
            self.t.state = "failed"
            self.t.note = "投放超时"
            return np.zeros(3, dtype=np.float32)
        if self.t.state == "failed":
            return np.zeros(3, dtype=np.float32)
        if self.t.state == "idle":
            self.t.state = "approach"
            self.t.note = "前往归位区"
        if self.t.state == "approach":
            cmd, target, remain = self.follower.command(
                self.m.pose, lookahead=0.62, speed=0.48, fine_distance=0.46, dt=dt)
            if self.follower.stuck:
                if self.replans >= 2:
                    self.t.state = "failed"
                    self.t.note = "归位路径受阻，重规划失败"
                    return np.zeros(3, dtype=np.float32)
                self._replan()
                self.m.log(f"投放路径停滞 · 扩大避障重规划 {self.replans}/2", "warn")
                return np.zeros(3, dtype=np.float32)
            if remain < 0.30:
                self.t.state = "final"
                self.phase_elapsed = 0.0
                self.t.note = "末端低速贴近归位区"
            return cmd
        if self.t.state == "final":
            dx = self.t.approach[0] - self.m.pose[0]
            dy = self.t.approach[1] - self.m.pose[1]
            yaw = self.m.pose[2]
            ex = math.cos(yaw) * dx + math.sin(yaw) * dy
            ey = -math.sin(yaw) * dx + math.cos(yaw) * dy
            self.phase_elapsed += dt
            cmd = np.array([
                float(np.clip(1.15 * ex, -0.20, 0.20)),
                float(np.clip(1.15 * ey, -0.20, 0.20)),
                float(np.clip(-1.6 * yaw, -0.35, 0.35)),
            ], dtype=np.float32)
            if math.hypot(dx, dy) < 0.07 or self.phase_elapsed > 2.2:
                self.t.state = "align"
                self.phase_elapsed = 0.0
                self.t.note = "对准归位区"
            return cmd
        if self.t.state == "align":
            err = _wrap(0.0 - self.m.pose[2])
            self.phase_elapsed += dt
            cmd = np.array([0.0, 0.0, float(np.clip(3.0 * err, -1.0, 1.0))], dtype=np.float32)
            if abs(err) < 0.10 or self.phase_elapsed > 1.8:
                self.t.state = "lower"
                self.phase_elapsed = 0.0
                self.target_level = max(self.placed, self.m.cargo.zone_level(self.category))
                self.target_xy = self._stack_target_xy()
                z = 0.101 + 0.20 * self.target_level
                self.m.arms.place(self.side, np.array([self.target_xy[0], self.target_xy[1], z]))
                self.t.note = "吸盘下放 · 箱体入位"
                self.m.log(
                    f"吸盘下放 {CATEGORY_ZH[self.category]} → 归位区 "
                    f"层 {self.target_level + 1}", "info")
            return cmd
        if self.t.state == "lower":
            self.phase_elapsed += dt
            z = 0.101 + 0.20 * self.target_level
            self.m.arms.place(self.side, np.array([self.target_xy[0], self.target_xy[1], z]))
            if self.m.arms.is_reached(self.side, 0.04) or self.phase_elapsed > 3.4:
                cargo = self.m.cargo.release(self.category, self.side)
                if cargo is not None:
                    self.placed += 1
                self.m.arms.retract(self.side)
                if cargo is not None:
                    self.m.log(
                        f"箱体落位 #{cargo.index} · {CATEGORY_ZH[self.category]} "
                        f"{'叠放' if self.target_level else '归位'}", "score")
                self.t.state = "raise"
                self.phase_elapsed = 0.0
            return np.zeros(3, dtype=np.float32)
        if self.t.state == "raise":
            self.phase_elapsed += dt
            if self.phase_elapsed > 0.25:
                nxt = self._next_side()
                if nxt == 0:
                    self.t.state = "retreat"
                    self.phase_elapsed = 0.0
                else:
                    self.replans = 0
                    self._begin_side(nxt)
                    self.t.state = "approach"
                    self.t.note = "换另一侧吸盘投放"
                    self.m.log("换另一侧吸盘 · 继续投放", "info")
            return np.zeros(3, dtype=np.float32)
        if self.t.state == "retreat":
            self.phase_elapsed += dt
            if self.phase_elapsed > 1.6:
                self.t.state = "done"
                return np.zeros(3, dtype=np.float32)
            return np.array([-0.30, 0.0, 0.0], dtype=np.float32)
        return np.zeros(3, dtype=np.float32)

    @property
    def done(self):
        return self.t.state in ("done", "failed")
    @property
    def done_legacy(self):  # pragma: no cover - compatibility marker
        return self.done


class ReturnTask:
    def __init__(self, mission):
        self.m = mission
        self.t = TaskState("return", timeout=25.0)
        self.follower = PathFollower()
        plan = mission.grid.plan(mission.pose[:2], mission.start_xy)
        self.follower.set(plan)
        self.t.state = "approach"
        self.t.note = "返回启动区"

    def tick(self, dt):
        self.t.elapsed += dt
        cmd, _, remain = self.follower.command(self.m.pose, lookahead=0.65, speed=0.55, fine_distance=0.35)
        if remain < 0.25 or self.t.elapsed > self.t.timeout:
            self.t.state = "done"
            self.m.finished = True
            return np.zeros(3, dtype=np.float32)
        return cmd

    @property
    def done(self):
        return self.t.state == "done"


class MissionController:
    """Reactive decision tree on top of three task state machines."""

    def __init__(self, cargo, grid: OccupancyGrid, scoring: RuleScoring, start=(7.6, 0.0)):
        self.cargo = cargo
        self.grid = grid
        self.scoring = scoring
        self.start_xy = tuple(start)
        self.task = None
        self.pose = np.zeros(3, dtype=np.float64)
        self.mission_time = 0.0
        self.started = False
        self.finished = False
        self.decision_path: list[str] = ["root"]
        self.reason = "等待启动"
        self.action = "idle"
        self.node_states: dict[str, str] = {}
        self.logs: list[dict] = []
        self.pick_failures: dict[int, float] = {}
        self.delivery_failures = 0
        self.last_decision_time = -1.0
        self.bar_crossed = False
        self.bar_latch = False
        self.carried_prev = 0
        self.delivered_total = 0
        self._last_log = ""
        self._status_text = "待机"
        self.m_robot = None

    # ------------------------------------------------------------------ logs
    def log(self, text: str, kind: str = "info"):
        if text == self._last_log:
            return
        self._last_log = text
        self.logs.append({"t": round(self.mission_time, 1), "kind": kind, "text": text})
        self.logs = self.logs[-40:]

    def reset(self, start=(7.6, 0.0)):
        self.start_xy = tuple(start)
        self.task = None
        self.pose[:] = 0.0
        self.mission_time = 0.0
        self.started = False
        self.finished = False
        self.decision_path = ["root"]
        self.reason = "等待启动"
        self.action = "idle"
        self.logs = []
        self.pick_failures = {}
        self.delivery_failures = 0
        self.bar_crossed = False
        self.bar_latch = False
        self.carried_prev = 0
        self.delivered_total = 0
        self._status_text = "待机"

    def start(self):
        self.started = True
        self.finished = False
        self.task = None
        self.log("自动任务启动 · 决策树上线", "start")

    # -------------------------------------------------------------- decisions
    def _zone_capacity(self, category: str) -> int:
        zx, zy = HOME[category]
        n = 0
        for c in self.cargo.cargo:
            if c.category != category or c.side != 0:
                continue
            p = self.cargo.position(c)
            if math.hypot(p[0] - zx, p[1] - zy) < 0.28 and p[2] < 0.5:
                n += 1
        n += len([c for c in self.cargo.cargo if c.side != 0 and c.category == category])
        return n

    def _choose_category(self):
        best = None
        for cat in CATEGORIES:
            remaining = [c for c in self.cargo.cargo if c.side == 0 and c.category == cat and not c.deposited_zone
                         and self.mission_time - self.pick_failures.get(c.index, -999.0) > 18.0]
            if not remaining or self._zone_capacity(cat) >= 2:
                continue
            nearest = min(remaining, key=lambda c: self._dist_to(c))
            score = 2.2 * min(2, len(remaining)) - 0.55 * self._dist_to(nearest) - (0.6 if self._zone_capacity(cat) >= 1 else 0.0)
            if best is None or score > best[0]:
                best = (score, cat, nearest)
        return best

    def _dist_to(self, c):
        p = self.cargo.position(c)
        return math.hypot(p[0] - self.pose[0], p[1] - self.pose[1])

    def _decide(self, dt: float) -> str:
        self.node_states = {}
        carried = self.cargo.carried
        left = MISSION_SECONDS - self.mission_time
        path = ["root"]
        # Safety guard first.
        if self.m_robot is not None and self.m_robot.fallen():
            self.node_states = {"guard": "active", "recover": "active"}
            self.decision_path = ["root", "guard", "recover"]
            self.reason = "姿态异常 · 安全恢复"
            self.action = "recover"
            return "recover"
        if left < 16 and len(carried) == 0:
            self.node_states = {"guard": "active", "return": "active"}
            self.decision_path = ["root", "guard", "return"]
            self.reason = "剩余时间不足 · 返回启动区"
            self.action = "return"
            return "return"
        if len(carried) >= CARRY_LIMIT:
            self.node_states = {"full": "active", "deliver": "active"}
            self.decision_path = ["root", "full", "deliver"]
            self.reason = "已满载 2 箱 · 前往归位区"
            self.action = "deliver"
            return "deliver"
        if len(carried) == 1:
            cat = carried[0].category
            remaining = [c for c in self.cargo.cargo if c.side == 0 and c.category == cat and not c.deposited_zone
                         and self.mission_time - self.pick_failures.get(c.index, -999.0) > 18.0]
            can_pair = bool(remaining) and self._zone_capacity(cat) < 2
            if can_pair:
                self.node_states = {"full": "active", "pair": "active", "pick_same": "active"}
                self.decision_path = ["root", "full", "pair", "pick_same"]
                self.reason = f"已载 {CATEGORY_ZH[cat]} · 优先配同类别第二箱"
                self.action = "pick_same"
                return "pick_same"
            self.node_states = {"full": "active", "pair": "active", "deliver_one": "active"}
            self.decision_path = ["root", "full", "pair", "deliver_one"]
            self.reason = f"无同类别可配对 · 先投放 {CATEGORY_ZH[cat]}"
            self.action = "deliver_one"
            return "deliver_one"
        available = [c for c in self.cargo.category_remaining()
                     if self.mission_time - self.pick_failures.get(c.index, -999.0) > 18.0]
        if available:
            self.node_states = {"empty": "active", "pick_new": "active"}
            self.decision_path = ["root", "empty", "pick_new"]
            self.reason = "空载 · 选择最优类别取箱"
            self.action = "pick_new"
            return "pick_new"
        self.node_states = {"empty": "active", "done": "active"}
        self.decision_path = ["root", "empty", "done"]
        self.reason = "物资全部处理完毕 · 返回启动区"
        self.action = "done"
        return "done"

    # ------------------------------------------------------------------- tick
    def step(self, pose: np.ndarray, robot, dt: float) -> np.ndarray:
        self.pose = np.asarray(pose, dtype=np.float64).copy()
        self.m_robot = robot
        if not self.started or self.finished:
            return np.zeros(3, dtype=np.float32)
        self.mission_time += dt
        if self.mission_time >= MISSION_SECONDS:
            self.finished = True
            self.log("180 s 比赛时间到", "end")
            return np.zeros(3, dtype=np.float32)
        # Bar-crossing bonus (only when actually above the bar).
        if not self.bar_latch and 11.5 < pose[0] < 11.75 and 0.5 < abs(pose[1]) < 1.35 and robot.pose()[0][2] > 0.55:
            self.bar_crossed = True
            self.bar_latch = True
            self.log("首次跨越挡车杆 +100", "score")
        if self.task is None or self.task.done:
            if self.task is not None:
                if getattr(self.task.t, "state", "") == "failed":
                    self.log(f"任务失败: {self.task.t.note}", "warn")
                    if isinstance(self.task, PickTask):
                        self.pick_failures[self.task.t.target] = self.mission_time
                    elif isinstance(self.task, DeliverTask):
                        self.delivery_failures += 1
                        if self.delivery_failures >= 2:
                            self.finished = True
                            self.log("归位连续失败 · 安全停止自主任务", "end")
                            return np.zeros(3, dtype=np.float32)
                elif isinstance(self.task, DeliverTask):
                    self.delivery_failures = 0
                self.task = None
            action = self._decide(dt)
            self._status_text = self.reason
            if action in ("deliver", "deliver_one"):
                carried = self.cargo.carried
                cat = carried[0].category if carried else "food"
                self.task = DeliverTask(self, cat)
                self.log(f"决策 → 投放 {CATEGORY_ZH[cat]} 至 {HOME[cat]}", "decision")
            elif action in ("pick_new", "pick_same"):
                if action == "pick_same" and self.cargo.carried:
                    cat = self.cargo.carried[0].category
                    candidates = [c for c in self.cargo.cargo if c.side == 0 and c.category == cat and not c.deposited_zone
                                  and self.mission_time - self.pick_failures.get(c.index, -999.0) > 18.0]
                    target = min(candidates, key=self._dist_to) if candidates else None
                else:
                    chosen = self._choose_category()
                    target = chosen[2] if chosen else None
                if target is None:
                    self.finished = True
                    self.log("没有可达物资 · 任务结束", "end")
                    return np.zeros(3, dtype=np.float32)
                # Avoid repeatedly failing on the same box.
                if self.mission_time - self.pick_failures.get(target.index, -999) < 8.0:
                    others = [c for c in self.cargo.category_remaining() if c.index != target.index]
                    if others:
                        target = min(others, key=self._dist_to)
                self.task = PickTask(self, target.index)
                self.log(f"决策 → 取箱 #{target.index} {CATEGORY_ZH[target.category]}", "decision")
            elif action == "return":
                self.task = ReturnTask(self)
                self.log("决策 → 返回启动区", "decision")
            elif action == "recover":
                self.task = None
                self.log("等待姿态恢复", "warn")
                return np.zeros(3, dtype=np.float32)
            elif action == "done":
                self.task = ReturnTask(self)
                self.log("决策 → 返回启动区", "decision")
            else:
                return np.zeros(3, dtype=np.float32)
        cmd = self.task.tick(dt) if self.task is not None else np.zeros(3, dtype=np.float32)
        if self.cargo.carried_count != self.carried_prev:
            if self.cargo.carried_count > self.carried_prev:
                self.log(f"双吸盘载运 ({self.cargo.carried_count}/2)", "pickup")
            self.carried_prev = self.cargo.carried_count
        return cmd

    # --------------------------------------------------------------- telemetry
    def telemetry(self):
        task_info = None
        if self.task is not None:
            task_info = {
                "kind": self.task.t.name,
                "state": self.task.t.state,
                "note": self.task.t.note,
                "target": self.task.t.target,
                "elapsed": round(self.task.t.elapsed, 1),
                "timeout": self.task.t.timeout,
            }
        return {
            "started": self.started,
            "finished": self.finished,
            "time": round(self.mission_time, 2),
            "time_left": round(max(0.0, MISSION_SECONDS - self.mission_time), 1),
            "decision_path": self.decision_path,
            "node_states": self.node_states,
            "reason": self.reason,
            "action": self.action,
            "status": self._status_text,
            "task": task_info,
            "logs": self.logs[-14:],
            "bar_crossed": self.bar_crossed,
            "carried": self.cargo.carried_count,
            "carry_limit": CARRY_LIMIT,
        }

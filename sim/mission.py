"""Block-logistics decision tree, task state machines, and rule-book scoring."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .config import (
    ARM_PICK_SIDE_OFFSET, ARM_PICK_STAND_OFFSET, ARM_PLACE_SIDE_OFFSET,
    ARM_PLACE_STAND_OFFSET, ARM_REACH_TOLERANCE, CARRY_LIMIT, CATEGORIES,
    CATEGORY_ZH, HOME, MISSION_SECONDS, PENALTY_WRONG_ZONE, ROBOT_RADIUS, SCORE_BAR,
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
        self.stuck_recoveries = 0
        self.coverage_wait = 0.0
        self.side = 1
        self.box_center = None
        self._dbg_t = -10.0
        self._compute_approach()

    # --------------------------------------------------------------- approach
    def _obstacles(self):
        # Keep the robot's full footprint clear of every box, including the
        # target.  The target used to be dropped from the obstacle set, so A*
        # happily routed the base through the 200 mm cube it was about to pick
        # and the swinging legs clipped it.  The pick stand-offs (0.42/0.28 m
        # in front, 0.46 m to the flank) are outside this ring, so the goal
        # stays free while the path keeps a leg-width margin.
        cargo_radius = 0.10 + ROBOT_RADIUS
        # The legs swing to 0.43 m from the base origin (measured), so give the
        # target box a slightly wider ring than the plain robot radius.
        target_radius = 0.10 + ROBOT_RADIUS + 0.04
        out = []
        for o in self.m.cargo.cargo:
            if o.side != 0:
                continue
            p = self.m._pos(o)
            radius = target_radius if o.index == self.cargo.index else cargo_radius
            out.append((float(p[0]), float(p[1]), radius))
        return out

    def _candidate_approaches(self):
        """Both arm flanks for the same box, ordered by the natural side.

        A layout can put another box, a wall or a scored stack on one flank.
        The old code always used the y-sign flank and failed the whole mission
        when that approach was blocked.  Planning both flanks lets the robot
        pick from the other side with the opposite arm without changing the
        box or the home layout.
        """
        p = self.m._pos(self.cargo)
        primary = 1 if p[1] > 0.0 else -1
        self.primary_side = primary
        # If one arm is already carrying a box, only the free arm may pick the
        # next one.  When both arms are free, keep the natural primary flank
        # (not always the left arm): forcing the left arm for a box near the
        # south edge puts the base against the boundary and the reach fails.
        occupied = {c.side for c in self.m.cargo.carried}
        if occupied:
            free = 1 if 1 not in occupied else -1
            sides = (free,)
        else:
            sides = (primary, -primary)
        out = []
        # Front-flank approaches are strongly preferred.  The weld is rigid and
        # the arm has no wrist-yaw axis, so the box keeps a world heading equal
        # to (shoulder->cup bearing at release) - (bearing at grasp).  A front
        # pick (0.42/0.28 m) and a front place (0.44/0.30 m) share almost the
        # same bearing, so the box lands square; a side pick (0.46 m to the
        # flank) leaves it rotated by ~70 deg, and a rotated box slides off a
        # stacked box.  The side approach therefore stays only as a fallback
        # for a front that is blocked by a wall or another box.
        for kind, xoff, yoff, penalty in (
            ("front", -ARM_PICK_STAND_OFFSET, ARM_PICK_SIDE_OFFSET, 0.0),
            ("side", 0.0, 0.46, 2.20),
        ):
            for side in sides:
                gx = float(np.clip(p[0] + xoff, 8.30, 13.72))
                gy = float(np.clip(p[1] - side * yoff, -1.86, 1.86))
                if any(abs(gx - g[0]) < 1e-6 and abs(gy - g[1]) < 1e-6 for _, g, _ in out):
                    continue
                out.append((side, (gx, gy), penalty))
        return out

    def _plan_best(self, start, extra_clearance=0):
        best = None
        obstacles = self._obstacles()
        for side, goal, penalty in self._candidate_approaches():
            plan = self.m.grid.plan(
                start, goal, obstacles,
                clear_start=True,
                extra_clearance=extra_clearance,
            )
            if not plan.ok:
                continue
            # Before driving to this box, make sure the resulting carried box
            # can actually leave the pick area and reach its home zone.  In a
            # clustered layout the pick approach can be a pocket: the robot
            # picks the box, then the delivery plan fails and it has no way out.
            zx, zy = HOME[self.cargo.category]
            home_goal = (zx - ARM_PLACE_STAND_OFFSET, zy - side * ARM_PLACE_SIDE_OFFSET)
            route = self.m.grid.plan(
                goal, home_goal, obstacles,
                clear_start=True, clear_goal=True,
            )
            if not route.ok:
                continue
            score = (plan.length + route.length * 0.15 + penalty
                     + (0.0 if side == self.primary_side else 0.20))
            if best is None or score < best[0]:
                best = (score, side, goal, plan)
        if best is None:
            return None
        _, side, goal, plan = best
        self.side = side
        self.t.approach = goal
        self.t.points = plan.points
        self.follower.set(plan)
        return best

    def _fail(self, note: str) -> None:
        """Mark the task failed and get the cup out of the scene.

        A refused or timed-out grasp used to leave the arm pointing at the box
        in ``pick`` mode while the base drove off, so the extended cup and
        forearm swept the storage area and pushed boxes around.  Retract
        immediately; the joint slew takes a fraction of a second.
        """
        self.t.state = "failed"
        self.t.note = note
        if self.m.arms is not None:
            self.m.arms.retract(self.side)

    def _compute_approach(self):
        self.replans = 0
        if self._plan_best(self.m.pose[:2]) is None:
            self._fail("取箱点无可行路径")

    def _replan(self):
        self.replans += 1
        if self._plan_best(self.m.pose[:2], extra_clearance=self.replans) is None:
            self._fail("取箱点无可行绕行路径")

    # -------------------------------------------------------------------- tick
    def tick(self, dt: float) -> np.ndarray:
        self.t.elapsed += dt
        if self.cargo.side != 0:
            self.t.state = "done"
            return np.zeros(3, dtype=np.float32)
        if self.t.elapsed > self.t.timeout:
            self._fail("取箱超时")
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
                    self._fail("路径受阻，重规划失败")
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
            if math.hypot(dx, dy) < 0.05 or self.phase_elapsed > 2.4:
                self.t.state = "align"
                self.t.note = "对准取货方向"
                self.phase_elapsed = 0.0
                self.m.log(
                    f"到达接近点 #{self.cargo.index} ({self.m.pose[0]:.2f},{self.m.pose[1]:.2f})",
                    "info")
            return cmd
        if self.t.state == "align":
            dx = self.t.approach[0] - self.m.pose[0]
            dy = self.t.approach[1] - self.m.pose[1]
            yaw = self.m.pose[2]
            ex = math.cos(yaw) * dx + math.sin(yaw) * dy
            ey = -math.sin(yaw) * dx + math.cos(yaw) * dy
            err = _wrap(0.0 - yaw)
            self.phase_elapsed += dt
            # Keep closing the last few centimetres while aligning.  The
            # compact arm has a smaller reach margin, so a 7 cm stand-off
            # error can put the box outside its workspace and produce a
            # straight, fully-stretched "wrong" IK pose.
            cmd = np.array([
                float(np.clip(0.9 * ex, -0.15, 0.15)),
                float(np.clip(0.9 * ey, -0.15, 0.15)),
                float(np.clip(3.0 * err, -1.0, 1.0)),
            ], dtype=np.float32)
            if (abs(err) < 0.10 and math.hypot(dx, dy) < 0.030) or self.phase_elapsed > 2.4:
                self.t.state = "reach"
                self.phase_elapsed = 0.0
                self.m.refresh_perception()
                self.box_center = self.m._pos(self.cargo)
                self.m.arms.pick(self.side, self.box_center)
                self.t.note = "机械臂伸出 · 吸盘对位箱顶"
                self.m.log(f"机械臂伸出 · 吸盘对位 #{self.cargo.index}", "info")
            return cmd
        if self.t.state == "reach":
            self.phase_elapsed += dt
            if not self.m.cargo.side_available(self.side):
                self._fail("目标机械臂已被占用")
                return np.zeros(3, dtype=np.float32)
            if self.box_center is None:
                self.box_center = self.m._pos(self.cargo)
            self.m.arms.pick(self.side, self.box_center)
            if self.m.arms.is_reached(self.side, ARM_REACH_TOLERANCE):
                box_quat = None
                if self.m.m_robot is not None:
                    box_quat = self.m.m_robot.data.xquat[self.cargo.body_id]
                # Coverage is a physical contact check against the actual box
                # top, not the arm's control target.  A cup overhanging an edge
                # must not attach.
                if self.m.arms.grasp_coverage(
                    self.side, self.m.cargo.position(self.cargo), box_quat
                ):
                    self.m.cargo.attach(self.cargo, self.side)
                else:
                    # The fixed camera can see a partial top while the arm is
                    # close.  Retry with one fresh visual centre before giving
                    # up; never weld with the cup overhanging an edge.
                    self.coverage_wait += dt
                    if self.coverage_wait < 0.9:
                        self.m.refresh_perception()
                        recentre = self.m._pos(self.cargo)
                        if float(np.linalg.norm(recentre - self.box_center)) > 0.004:
                            self.box_center = recentre
                            self.m.arms.pick(self.side, self.box_center)
                            self.m.log(
                                f"吸盘覆盖不足 #{self.cargo.index} · 视觉微调", "info")
                        return np.zeros(3, dtype=np.float32)
                    self._fail("吸盘未完全覆盖箱顶")
                    self.m.log(
                        f"吸盘未完全覆盖 #{self.cargo.index} 箱顶 · 不吸附",
                        "warn",
                    )
                    return np.zeros(3, dtype=np.float32)
                self.m.arms.carry(self.side)
                self.t.state = "lift"
                self.phase_elapsed = 0.0
                self.t.note = "吸盘吸附 · 举升到高位"
                self.m.log(
                    f"吸盘吸附 #{self.cargo.index} · 举升到高位",
                    "pickup")
            elif self.phase_elapsed > 3.4:
                self._fail("吸盘未到达箱顶")
                self.m.log(f"吸盘取箱失败 #{self.cargo.index} · 超出工作空间", "warn")
            return np.zeros(3, dtype=np.float32)
        if self.t.state == "lift":
            self.phase_elapsed += dt
            self.m.arms.carry(self.side)
            if self.phase_elapsed > 0.40:
                self.t.state = "done"
            return np.zeros(3, dtype=np.float32)
        return np.zeros(3, dtype=np.float32)

    def on_stuck(self, mission) -> None:
        """Back off once and replan; fail the target on the second block."""
        self.stuck_recoveries += 1
        if self.t.state in ("approach", "final", "align") and self.stuck_recoveries < 2:
            self._replan()
            if self.t.state != "failed":
                self.t.state = "approach"
                self.t.note = "底盘卡死后重新规划"
                self.phase_elapsed = 0.0
                return
        self._fail("底盘反复卡死")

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
        self.stuck_recoveries = 0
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
        obstacles = []
        for o in self.m.cargo.cargo:
            if o.side != 0:
                continue
            p = self.m._pos(o)
            # The box already in the target zone is the stack base; keep it
            # passable enough to reach the placement point, but protect every
            # other box with the robot's full footprint.
            if math.hypot(p[0] - self.zone[0], p[1] - self.zone[1]) < 0.55:
                radius = 0.26
            elif any(math.hypot(p[0] - hx, p[1] - hy) < 0.65 for hx, hy in HOME.values()):
                radius = 0.10 + ROBOT_RADIUS + 0.08
            else:
                radius = 0.10 + ROBOT_RADIUS
            obstacles.append((p[0], p[1], radius))
        plan = self.m.grid.plan(
            self.m.pose[:2], self.t.approach, obstacles,
            clear_start=True, clear_goal=True)
        self.t.points = plan.points
        self.follower.set(plan)
        self.target_level = max(self.placed, self.m.cargo.zone_level(self.category))
        if not plan.ok:
            self._abort("归位区无可行路径")

    def _abort(self, note: str) -> None:
        """Failed delivery: keep the already grasped box high, not on the floor.

        If the base gives up mid-placement, the cup may still hold a box at
        ground level.  Driving to the next task like that drags the box through
        the field, so bring every carried box back to the carry pose first.
        """
        self.t.state = "failed"
        self.t.note = note
        if self.m.arms is not None:
            for cargo in self.m.cargo.carried:
                self.m.arms.carry(cargo.side)

    def _replan(self):
        self.replans += 1
        obstacles = []
        for o in self.m.cargo.cargo:
            if o.side != 0:
                continue
            p = self.m._pos(o)
            if math.hypot(p[0] - self.zone[0], p[1] - self.zone[1]) < 0.55:
                radius = 0.26
            elif any(math.hypot(p[0] - hx, p[1] - hy) < 0.65 for hx, hy in HOME.values()):
                radius = 0.10 + ROBOT_RADIUS + 0.08
            else:
                radius = 0.10 + ROBOT_RADIUS
            obstacles.append((p[0], p[1], radius))
        plan = self.m.grid.plan(
            self.m.pose[:2], self.t.approach, obstacles,
            clear_start=True, clear_goal=True, extra_clearance=self.replans)
        self.t.points = plan.points
        self.follower.set(plan)
        if not plan.ok:
            self._abort("归位区无可行绕行路径")

    def _stack_target_xy(self):
        """Place a stacked box on the actual lower box, not the nominal centre."""
        if self.target_level <= 0:
            return self.zone
        candidates = []
        for c in self.m.cargo.cargo:
            if c.side != 0 or c.category != self.category:
                continue
            p = self.m._pos(c)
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
            self._abort("投放超时")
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
                    self._abort("归位路径受阻，重规划失败")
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
            if math.hypot(dx, dy) < 0.05 or self.phase_elapsed > 2.4:
                self.t.state = "align"
                self.phase_elapsed = 0.0
                self.t.note = "对准归位区"
            return cmd
        if self.t.state == "align":
            dx = self.t.approach[0] - self.m.pose[0]
            dy = self.t.approach[1] - self.m.pose[1]
            yaw = self.m.pose[2]
            ex = math.cos(yaw) * dx + math.sin(yaw) * dy
            ey = -math.sin(yaw) * dx + math.cos(yaw) * dy
            err = _wrap(0.0 - yaw)
            self.phase_elapsed += dt
            cmd = np.array([
                float(np.clip(0.9 * ex, -0.15, 0.15)),
                float(np.clip(0.9 * ey, -0.15, 0.15)),
                float(np.clip(3.0 * err, -1.0, 1.0)),
            ], dtype=np.float32)
            if (abs(err) < 0.10 and math.hypot(dx, dy) < 0.030) or self.phase_elapsed > 2.4:
                self.t.state = "lower"
                self.phase_elapsed = 0.0
                self.m.refresh_perception()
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
            if self.m.arms.is_reached(self.side, 0.008) or self.phase_elapsed > 4.0:
                cargo = self.m.cargo.release(self.category, self.side)
                if cargo is not None:
                    self.placed += 1
                    if self.m.perception is not None:
                        self.m.perception.set_position(
                            cargo,
                            np.array([self.target_xy[0], self.target_xy[1], z], dtype=np.float64),
                        )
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
            # Keep the base still until the suction has finished its vertical
            # retract.  The retract target is a world point; driving away while
            # it is still active makes the arm chase a point behind the robot
            # and produces a fully-stretched / yaw-limit "wrong" solution.
            arm_mode = self.m.arms.arms[self.side].mode if self.side else "stow"
            if (arm_mode == "stow" and self.phase_elapsed > 0.45) or self.phase_elapsed > 1.5:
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

    def on_stuck(self, mission) -> None:
        self.stuck_recoveries += 1
        if self.t.state in ("approach", "final", "align") and self.stuck_recoveries < 2:
            self._replan()
            if self.t.state != "failed":
                self.t.state = "approach"
                self.t.note = "底盘卡死后重新规划"
                self.phase_elapsed = 0.0
                return
        self.t.state = "failed"
        self.t.note = "底盘反复卡死"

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
        self.stuck_recoveries = 0
        plan = mission.grid.plan(mission.pose[:2], mission.start_xy, clear_start=True)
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

    def on_stuck(self, mission) -> None:
        self.stuck_recoveries += 1
        if self.stuck_recoveries < 2:
            plan = mission.grid.plan(mission.pose[:2], mission.start_xy, clear_start=True)
            if plan.ok:
                self.follower.set(plan)
                self.t.state = "approach"
                return
        self.t.state = "done"
        mission.finished = True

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
        self.unreachable: set[int] = set()
        self.delivery_failures = 0
        self.stuck_events = 0
        self._stuck_pose: np.ndarray | None = None
        self._stuck_elapsed = 0.0
        self._backoff_remaining = 0.0
        self.last_decision_time = -1.0
        self.bar_crossed = False
        self.bar_latch = False
        self.carried_prev = 0
        self.delivered_total = 0
        self._last_log = ""
        self._status_text = "待机"
        self.m_robot = None
        self.arms = None
        self.perception = None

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
        self.unreachable = set()
        self.delivery_failures = 0
        self.stuck_events = 0
        self._stuck_pose = None
        self._stuck_elapsed = 0.0
        self._backoff_remaining = 0.0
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

    # -------------------------------------------------------------- positions
    def _pos(self, cargo) -> np.ndarray:
        """Box centre used for control, never ``data.xpos`` for free boxes.

        A held box is known from the arm/cup kinematics; a free or delivered
        box comes from the depth-camera world model.  If the camera has not
        seen a box yet, the confirmed layout position is used as a prior.
        """
        if cargo.side != 0 and self.arms is not None and self.m_robot is not None:
            pos, _ = self.arms.carried_box_pose(cargo.side, self.m_robot.pose()[1])
            return np.asarray(pos, dtype=np.float64)
        if self.perception is not None:
            return self.perception.position(cargo)
        return np.asarray(cargo.initial, dtype=np.float64)

    def refresh_perception(self) -> None:
        """Take a fresh depth scan at the current arm/base pose."""
        if self.perception is None or self.m_robot is None:
            return
        pos, quat, _ = self.m_robot.pose()
        self.perception.update(pos, quat, float(self.m_robot.data.time))

    # -------------------------------------------------------------- decisions
    def _zone_capacity(self, category: str) -> int:
        zx, zy = HOME[category]
        n = 0
        for c in self.cargo.cargo:
            if c.category != category or c.side != 0:
                continue
            p = self._pos(c)
            if math.hypot(p[0] - zx, p[1] - zy) < 0.28 and p[2] < 0.5:
                n += 1
        n += len([c for c in self.cargo.cargo if c.side != 0 and c.category == category])
        return n

    def _choose_category(self):
        best = None
        for cat in CATEGORIES:
            remaining = [c for c in self.cargo.cargo
                         if c.side == 0 and c.category == cat and not c.deposited_zone
                         and c.index not in self.unreachable]
            if not remaining or self._zone_capacity(cat) >= 2:
                continue
            nearest = min(remaining, key=lambda c: self._dist_to(c))
            score = 2.2 * min(2, len(remaining)) - 0.55 * self._dist_to(nearest) - (0.6 if self._zone_capacity(cat) >= 1 else 0.0)
            if best is None or score > best[0]:
                best = (score, cat, nearest)
        return best

    def _dist_to(self, c):
        p = self._pos(c)
        return math.hypot(p[0] - self.pose[0], p[1] - self.pose[1])

    def _pair_candidates(self, category: str):
        """Same-category boxes that are far enough from the carried box.

        If two boxes of one class end up touching (a pushed box, or a tight
        layout), the robot cannot pick the second while carrying the first:
        the carried box blocks the free arm and the cup.  Do not enter that
        loop; deliver the first box instead.
        """
        carried_positions = [self._pos(c) for c in self.cargo.carried]
        out = []
        for c in self.cargo.cargo:
            if c.side != 0 or c.category != category or c.deposited_zone:
                continue
            if c.index in self.unreachable:
                continue
            p = self._pos(c)
            if any(math.hypot(p[0] - q[0], p[1] - q[1]) < 0.55 for q in carried_positions):
                continue
            out.append(c)
        return out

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
            remaining = self._pair_candidates(cat)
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
                     if c.index not in self.unreachable]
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
                        self.unreachable.add(self.task.t.target)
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
                    candidates = self._pair_candidates(cat)
                    target = min(candidates, key=self._dist_to) if candidates else None
                else:
                    chosen = self._choose_category()
                    target = chosen[2] if chosen else None
                if target is None:
                    if self.cargo.carried:
                        # The pairing candidate disappeared after the decision
                        # (for example it was pushed next to the carried box):
                        # deliver what is already held instead of ending.
                        cat = self.cargo.carried[0].category
                        self.task = DeliverTask(self, cat)
                        self.log(f"配对目标失效 · 先投放 {CATEGORY_ZH[cat]}", "warn")
                        cmd = self.task.tick(dt)
                        return self._stuck_guard(cmd, dt)
                    self.finished = True
                    self.log("没有可达物资 · 任务结束", "end")
                    return np.zeros(3, dtype=np.float32)
                # A failed target is permanently blacklisted for this run.
                # Retrying it after a timeout is how the old controller could
                # spend the remaining match time cycling through blocked boxes.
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
        cmd = self._stuck_guard(cmd, dt)
        if self.cargo.carried_count != self.carried_prev:
            if self.cargo.carried_count > self.carried_prev:
                self.log(f"双吸盘载运 ({self.cargo.carried_count}/2)", "pickup")
            self.carried_prev = self.cargo.carried_count
        return cmd

    # --------------------------------------------------------------- stuck guard
    def _stuck_guard(self, cmd: np.ndarray, dt: float) -> np.ndarray:
        """Detect a physically blocked base and back off before replanning.

        The path follower only detects being stuck while still far from the
        goal.  Near a stack or with an arbitrary box layout, the robot can sit
        in ``final/align`` pushing a box forever.  This guard watches the actual
        base motion whenever a non-zero locomotion command is issued and asks
        the task for one recovery attempt (back off + replan), then fails the
        task instead of exhausting the match clock.
        """
        cmd = np.asarray(cmd, dtype=np.float32)
        if self._backoff_remaining > 0.0:
            self._backoff_remaining -= dt
            return np.array([-0.30, 0.0, 0.0], dtype=np.float32)
        if self.task is None or self.task.done:
            self._stuck_pose = None
            self._stuck_elapsed = 0.0
            return cmd
        effort = abs(float(cmd[0])) + abs(float(cmd[1])) + 0.25 * abs(float(cmd[2]))
        if effort < 0.06:
            self._stuck_pose = None
            self._stuck_elapsed = 0.0
            return cmd
        if self._stuck_pose is None:
            self._stuck_pose = self.pose.copy()
            self._stuck_elapsed = 0.0
            return cmd
        self._stuck_elapsed += dt
        if self._stuck_elapsed < 1.4:
            return cmd
        moved = float(np.linalg.norm(self.pose[:2] - self._stuck_pose[:2]))
        turned = abs(_wrap(float(self.pose[2] - self._stuck_pose[2])))
        self._stuck_pose = self.pose.copy()
        self._stuck_elapsed = 0.0
        if moved > 0.025 or turned > 0.06:
            return cmd
        self.stuck_events += 1
        self._backoff_remaining = 0.70
        self._stuck_pose = None
        self.log(f"底盘卡死检测 · 后退重试 ({self.stuck_events})", "warn")
        if hasattr(self.task, "on_stuck"):
            self.task.on_stuck(self)
        else:
            self.task.t.state = "failed"
            self.task.t.note = "底盘卡死"
        return np.array([-0.30, 0.0, 0.0], dtype=np.float32)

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
            "unreachable": sorted(self.unreachable),
            "stuck_events": self.stuck_events,
        }

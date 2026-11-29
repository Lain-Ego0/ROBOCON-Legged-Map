"""Generate the obstacle reference route from waypoints.

The route is what the operator "hands over" to the robot: a dense polyline in
field coordinates.  This script expands the rule-book checkpoints with the same
A* used by the planner, so the dense line stays clear of walls and bars, then
writes it to ``sim/routes/obstacle_default.json`` (edit that file by hand to
change the line).

    ./scripts/with_project_env.sh python scripts/make_route.py
"""
from __future__ import annotations

import argparse
import math
import pathlib
import sys

import mujoco

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim import scene as scene_builder  # noqa: E402
from sim.config import OBSTACLE_ROUTE, OBSTACLE_ROUTE_FILE  # noqa: E402
from sim.planning import OccupancyGrid  # noqa: E402
from sim.route import ReferenceRoute  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(OBSTACLE_ROUTE_FILE))
    parser.add_argument("--speed", type=float, default=0.5)
    parser.add_argument("--step", type=float, default=0.12)
    args = parser.parse_args()

    scene_path = scene_builder.SCENE_OBSTACLE
    if not scene_path.exists():
        scene_builder.build("obstacle")
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    grid = OccupancyGrid(model, data)

    checkpoints = [(float(p[0]), float(p[1])) for p in OBSTACLE_ROUTE]
    line = [checkpoints[0]]
    for a, b in zip(checkpoints, checkpoints[1:]):
        plan = grid.plan(a, b, clear_start=True, clear_goal=True)
        if not plan.ok:
            print(f"[route] no plan {a} -> {b}; using the straight segment", file=sys.stderr)
            line.append(b)
            continue
        line.extend(plan.points[1:])
        gap = math.hypot(line[-1][0] - b[0], line[-1][1] - b[1])
        if gap > 0.2:
            line.append(b)
    route = ReferenceRoute.from_waypoints(line, cruise=args.speed, step=args.step,
                                          name="obstacle-default")
    route.save(args.out)
    print(f"[route] {args.out}: {len(route.points)} points, {route.length:.1f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

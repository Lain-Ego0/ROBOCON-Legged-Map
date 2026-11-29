"""Build the combined ROBOCON 2027 MuJoCo scene (field + S-Dog + cargo)."""
from __future__ import annotations

import pathlib
import re

from .config import (
    ARM_CUP_OFFSET, ARM_CUP_RADIUS, ARM_LINK_FORE, ARM_LINK_UPPER,
    ARM_SHOULDER, CARGO_MASS,
)

HERE = pathlib.Path(__file__).resolve().parent
ASSETS = HERE / "assets"
FIELD = ASSETS / "field.xml"
ROBOT = ASSETS / "sdog2.xml"
# Two independent worlds: the logistics mission (arms + cargo) and the
# obstacle course (locomotion only, no arms, no cargo).
SCENE = ASSETS / "scene.xml"
SCENE_OBSTACLE = ASSETS / "scene_obstacle.xml"
SCENES = {"mission": SCENE, "obstacle": SCENE_OBSTACLE}

# Cargo categories in rule-book order.
CATEGORIES = ("food", "tool", "instrument", "medicine")
CATEGORY_COLORS = {
    "food": "0.16 0.78 0.42 1",
    "tool": "0.62 0.68 0.76 1",
    "instrument": "0.20 0.50 0.96 1",
    "medicine": "0.94 0.28 0.30 1",
}
# Storage slots: two rows of four, 1.0 m pitch.  Row order is announced before
# the match; the far row is randomised.  This is one valid draw.
STORAGE = [
    (9.30, -1.50, "food"), (9.30, -0.50, "tool"),
    (9.30, 0.50, "instrument"), (9.30, 1.50, "medicine"),
    (10.30, -1.50, "medicine"), (10.30, -0.50, "instrument"),
    (10.30, 0.50, "tool"), (10.30, 1.50, "food"),
]
HOME = [
    (12.85, -1.35, "food"),
    (12.85, -0.45, "tool"),
    (12.85, 0.45, "instrument"),
    (12.85, 1.35, "medicine"),
]
HOME_COLORS = {
    "food": "0.12 0.78 0.38 1",
    "tool": "0.58 0.63 0.70 1",
    "instrument": "0.18 0.45 0.96 1",
    "medicine": "0.91 0.22 0.26 1",
}


def _section(text: str, tag: str, end_marker: str | None = None) -> str:
    """Return a complete top-level XML section, matching nested tags correctly."""
    start = text.index(f"<{tag}>")
    end = text.rfind(f"</{tag}>", 0, text.index(end_marker) if end_marker else len(text))
    return text[start:end + len(tag) + 3]


def _robot_fragment() -> tuple[str, str, str, str]:
    robot = ROBOT.read_text(encoding="utf-8")
    default_block = _section(robot, "default", "<asset>")
    inner = default_block[len("<default>"):-len("</default>")]
    # Do not install an unnamed default: it would silently change every field
    # geom's collision flags.  Scope robot materials to a named class.
    defaults = f'<default class="sdog_visual">{inner}</default>'
    assets = _section(robot, "asset")[len("<asset>"):-len("</asset>")]
    world = _section(robot, "worldbody")[len("<worldbody>"):-len("</worldbody>")]
    actuators = _section(robot, "actuator")[len("<actuator>"):-len("</actuator>")]
    # Every visual robot geom uses the named class so the field remains untouched.
    world = re.sub(r'<geom mesh="([A-Za-z0-9_]+_vis)"', r'<geom class="sdog_visual" mesh="\1"', world)
    return defaults, assets, world, actuators


def _arms_fragment() -> str:
    """Two four-joint arms rigidly rooted on base_link, each ending in a cup.

    The joint chain is yaw (z) + shoulder pitch (y) + elbow pitch (y) + wrist
    pitch (y).  Every joint is a single-axis hinge driven by a position
    actuator, so the arm is part of the robot dynamics instead of a mocap
    decoration.  The cup points along the wrist frame -z; the controller keeps
    that face vertical by commanding ``wrist = -(yaw + shoulder + elbow)``.
    """
    parts: list[str] = []
    for side, tag in ((1, "L"), (-1, "R")):
        parts.append(f"""
    <body name="arm_{tag}_mount" pos="{ARM_SHOULDER[0]:.4f} {side*ARM_SHOULDER[1]:.4f} {ARM_SHOULDER[2]:.4f}">
      <joint name="arm_{tag}_yaw" type="hinge" axis="0 0 1" limited="true" range="-2.8 2.8"
             armature="0.008" damping="0.05" frictionloss="0.008"/>
      <inertial pos="0 0 0" mass="0.020" diaginertia="0.00001 0.00001 0.00001"/>
      <geom name="arm_{tag}_mount_geom" type="cylinder" size="0.024 0.012"
            rgba="0.15 0.17 0.21 1" contype="8" conaffinity="5"/>
      <body name="arm_{tag}_upper" pos="0 0 0">
        <joint name="arm_{tag}_shoulder" type="hinge" axis="0 1 0" limited="true" range="-1.8 1.8"
               armature="0.010" damping="0.04" frictionloss="0.008"/>
        <inertial pos="{ARM_LINK_UPPER*0.5:.4f} 0 0" mass="0.060" diaginertia="0.00003 0.0005 0.0005"/>
        <geom name="arm_{tag}_upper_geom" type="capsule"
              fromto="0 0 0 {ARM_LINK_UPPER:.4f} 0 0" size="0.015"
              rgba="0.70 0.74 0.80 1" contype="8" conaffinity="5"/>
        <geom name="arm_{tag}_shoulder_geom" type="sphere" size="0.026"
              rgba="0.12 0.14 0.17 1" contype="8" conaffinity="5"/>
        <body name="arm_{tag}_fore" pos="{ARM_LINK_UPPER:.4f} 0 0">
          <joint name="arm_{tag}_elbow" type="hinge" axis="0 1 0" limited="true" range="-2.5 2.5"
                 armature="0.008" damping="0.03" frictionloss="0.008"/>
          <inertial pos="{ARM_LINK_FORE*0.5:.4f} 0 0" mass="0.040" diaginertia="0.00002 0.0003 0.0003"/>
          <geom name="arm_{tag}_fore_geom" type="capsule"
                fromto="0 0 0 {ARM_LINK_FORE:.4f} 0 0" size="0.012"
                rgba="0.76 0.80 0.86 1" contype="8" conaffinity="5"/>
          <geom name="arm_{tag}_elbow_geom" type="sphere" size="0.024"
                rgba="0.12 0.14 0.17 1" contype="8" conaffinity="5"/>
          <body name="arm_{tag}_wrist" pos="{ARM_LINK_FORE:.4f} 0 0">
            <joint name="arm_{tag}_wrist_joint" type="hinge" axis="0 1 0" limited="true"
                   range="-2.5 2.5" armature="0.006" damping="0.025" frictionloss="0.004"/>
            <inertial pos="0 0 -0.012" mass="0.025" diaginertia="0.00001 0.00001 0.00001"/>
            <geom name="arm_{tag}_wrist_geom" type="sphere" size="0.024"
                  rgba="0.12 0.14 0.17 1" contype="8" conaffinity="5"/>
            <!-- Compact vacuum tool: 0.10 m from wrist origin to the cup face.
                 Cup geoms use collision bit 32; a grasped box excludes only
                 this suction interface, not the rest of the robot/arm. -->
            <geom name="arm_{tag}_cup_base_geom" type="cylinder" size="0.028 0.008"
                  pos="0 0 -0.010" rgba="0.10 0.11 0.13 1" contype="32" conaffinity="5"/>
            <geom name="arm_{tag}_cup_rim_geom" type="cylinder" size="{ARM_CUP_RADIUS:.4f} 0.005"
                  pos="0 0 -0.026" rgba="0.035 0.040 0.045 1" contype="32" conaffinity="5"/>
            <geom name="arm_{tag}_cup_stem_geom" type="cylinder" size="0.010 0.022"
                  pos="0 0 -0.052" rgba="0.20 0.22 0.25 1" contype="32" conaffinity="5"/>
            <geom name="arm_{tag}_cup_bellows_geom" type="cylinder" size="0.016 0.014"
                  pos="0 0 -0.086" rgba="0.12 0.13 0.15 1" contype="32" conaffinity="5"/>
            <site name="arm_{tag}_cup_site" pos="0 0 -{ARM_CUP_OFFSET:.4f}" size="0.008"
                  rgba="0 0 0 0"/>
          </body>
        </body>
      </body>
    </body>""")
    return "\n".join(parts)


def _arm_actuators_fragment() -> str:
    rows: list[str] = []
    for tag in ("L", "R"):
        rows.append(
            f'    <position name="arm_{tag}_yaw" joint="arm_{tag}_yaw" kp="35" kv="3.5" '
            f'ctrlrange="-2.8 2.8" forcerange="-12 12"/>'
        )
        rows.append(
            f'    <position name="arm_{tag}_shoulder" joint="arm_{tag}_shoulder" kp="70" kv="6" '
            f'ctrlrange="-1.8 1.8" forcerange="-18 18"/>'
        )
        rows.append(
            f'    <position name="arm_{tag}_elbow" joint="arm_{tag}_elbow" kp="55" kv="5" '
            f'ctrlrange="-2.5 2.5" forcerange="-14 14"/>'
        )
        rows.append(
            f'    <position name="arm_{tag}_wrist" joint="arm_{tag}_wrist_joint" kp="24" kv="2.5" '
            f'ctrlrange="-2.5 2.5" forcerange="-8 8"/>'
        )
    return "\n".join(rows)


def _grasp_equalites_fragment() -> str:
    rows = []
    for tag in ("L", "R"):
        for i in range(8):
            rows.append(
                f'    <weld name="grasp_{tag}_{i}" body1="arm_{tag}_wrist" body2="block_{i}" '
                f'active="false" solref="0.002 1" solimp="0.98 0.999 0.0001"/>'
            )
    return "\n".join(rows)


def build(kind: str = "mission") -> pathlib.Path:
    """Compose one of the compiled scenes and return its path.

    ``kind="mission"`` keeps the dual suction arms and the eight cargo boxes;
    ``kind="obstacle"`` is a locomotion-only world (field + robot) so the
    obstacle simulator does not pay for arm actuation, cargo contacts or grasp
    constraints.
    """
    if kind not in SCENES:
        raise ValueError(f"unknown scene kind: {kind}")
    mission = kind == "mission"
    field = FIELD.read_text(encoding="utf-8")
    defaults, robot_assets, robot_world, actuators = _robot_fragment()

    # Correct the rule-book home-zone colours (the source map had R/G swapped).
    for home_kind, rgba in HOME_COLORS.items():
        field = re.sub(
            rf'(<geom name="extra_home_{home_kind}"[^>]*?rgba=")[^"]+(")',
            rf'\g<1>{rgba}\g<2>', field, count=1,
        )

    arms = _arms_fragment() if mission else ""
    arm_actuators = _arm_actuators_fragment() if mission else ""

    # Embed the robot assets and scoped defaults.
    field = field.replace(
        '<compiler angle="radian" coordinate="local" />',
        '<compiler angle="radian" coordinate="local" meshdir="meshes"/>', 1)
    field_default = _section(field, "default", "<option")
    merged_default = field_default[: -len("</default>")] + f"  {defaults}\n  </default>"
    field = field.replace(field_default, merged_default, 1)
    floor_assets = (
        '    <texture name="field_checker" type="2d" builtin="checker" mark="none" '
        'rgb1="0.54 0.45 0.10" rgb2="0.58 0.49 0.11" width="256" height="256"/>\n'
        '    <material name="field_material" texture="field_checker" texuniform="true" '
        'texrepeat="12 6" reflectance="0.04"/>\n'
    )
    field = field.replace('</asset>', floor_assets + robot_assets + '\n  </asset>', 1)

    # Cargo boxes.  Collision flags are explicit because the robot default class
    # only covers robot geoms.
    blocks = []
    for i, (x, y, category) in zip(range(len(STORAGE) if mission else 0), STORAGE):
        # Rule book: 200 mm cube, mass <= 0.3 kg.  Collision bits expose the
        # box to the robot (bit 2), the field/walls (bit 1) and the other boxes
        # (bit 4); boxes therefore cannot be walked or driven through.
        blocks.append(
            f'    <body name="block_{i}" pos="{x} {y} 0.101">'
            f'<freejoint name="block_{i}_joint"/>'
            f'<geom name="block_{i}_geom" type="box" size="0.1 0.1 0.1" '
            f'rgba="{CATEGORY_COLORS[category]}" mass="{CARGO_MASS:.3f}" '
            f'friction="1.2 0.02 0.001" contype="5" conaffinity="15"/></body>'
        )
    # The arm roots must live inside base_link, not in the worldbody.
    base_close = robot_world.rfind('</body>')
    if base_close < 0:  # pragma: no cover - defensive
        raise RuntimeError("robot worldbody has no base_link closing tag")
    # Visual depth-camera pod.  It is non-colliding and lives inside
    # base_link so the browser's dynamic-body path follows the robot.
    camera_pod = (
        '    <geom name="perception_camera_geom" type="box" '
        'size="0.045 0.0125 0.0125" pos="0.06 0 0.26" '
        'rgba="0.06 0.07 0.09 1" contype="0" conaffinity="0"/>'
    )
    robot_body = (
        robot_world[:base_close] + '\n' + (arms + '\n' if arms else '')
        + camera_pod + '\n  ' + robot_world[base_close:]
    )
    field = field.replace(
        '</worldbody>',
        robot_body + '\n' + '\n'.join(blocks) + '\n  </worldbody>', 1)
    actuator_block = f'<actuator>{actuators}\n{arm_actuators}</actuator>\n'
    if not mission:
        actuator_block = f'<actuator>{actuators}</actuator>\n'
    field = field.replace('</mujoco>', actuator_block + '</mujoco>', 1)
    sensor_block = (
        '<sensor><accelerometer name="imu_accel" site="imu_lidar_site"/>'
        '<gyro name="imu_gyro" site="imu_lidar_site"/></sensor>\n'
    )
    if mission:
        sensor_block += f'<equality>{_grasp_equalites_fragment()}</equality>\n'
    field = field.replace('</mujoco>', sensor_block + '</mujoco>', 1)

    # Cinematic viewport and lighting for the WebUI.
    field = re.sub(
        r'<global azimuth="[^"]*" elevation="[^"]*" />',
        '<global azimuth="-130" elevation="-20" offwidth="1600" offheight="900"/>',
        field, count=1)
    if '<quality ' not in field:
        field = field.replace(
            '<visual>\n',
            '<visual>\n    <quality shadowsize="8192" offsamples="4"/>\n', 1)
    field = field.replace(
        '<light pos="0 0 8" directional="true" dir="0 0 -1"/>',
        '<light pos="6 0 8" directional="true" dir="0 0 -1" diffuse="0.75 0.75 0.75" castshadow="true"/>'
        '<light pos="-6 4 6" directional="true" dir="0 0 -1" diffuse="0.22 0.25 0.30"/>', 1)
    field = field.replace(
        '<texture name="terrain_checker" type="2d" builtin="checker" mark="edge" rgb1="0.08 0.20 0.38" rgb2="0.24 0.50 0.78" markrgb="0.86 0.93 1.0" width="300" height="300" />',
        '<texture name="terrain_checker" type="2d" builtin="checker" mark="edge" rgb1="0.045 0.065 0.10" rgb2="0.075 0.11 0.16" markrgb="0.20 0.30 0.42" width="300" height="300" />', 1)
    field = field.replace('<map fogstart="15.565" fogend="50.94" />', '<map fogstart="22" fogend="70" />', 1)

    for floor_name in ("arena", "extra_area_floor"):
        pattern = re.compile(rf'(<geom name="{floor_name}".*?)(/?>)', re.S)

        def _floor_mat(match):
            tag = match.group(1)
            tag = re.sub(r'rgba="[^"]*"', 'rgba="0.55 0.45 0.10 1"', tag)
            if 'material=' not in tag:
                tag = tag.rstrip() + ' material="field_material"'
            return tag + match.group(2)

        field = pattern.sub(_floor_mat, field, count=1)
    field = field.replace('rgba="1.0 0.55 0.0 1"', 'rgba="0.58 0.30 0.06 1"')
    field = field.replace('<headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0" />',
                          '<headlight diffuse="0.46 0.46 0.46" ambient="0.17 0.17 0.17" specular="0.04 0.04 0.04" />')
    field = field.replace('diffuse="0.75 0.75 0.75" castshadow="true"', 'diffuse="0.55 0.55 0.55" castshadow="true"')

    # Collision bits: bit 1 = field/walls, bit 2 = robot, bit 4 = cargo.  The
    # floors participate in all three masks; cargo boxes collide with the
    # robot and can no longer be passed through.
    for floor_name in ("ground", "arena", "extra_area_floor"):
        pattern = re.compile(rf'(<geom name="{floor_name}".*?)(/?>)', re.S)

        def _floor(match, _name=floor_name):
            tag = re.sub(r'contype="[^"]*"', '', match.group(1))
            tag = re.sub(r'conaffinity="[^"]*"', '', tag)
            return tag.rstrip() + ' contype="5" conaffinity="5"' + match.group(2)

        field = pattern.sub(_floor, field, count=1)
    field = "\n".join(line.rstrip() for line in field.splitlines()) + "\n"
    target = SCENES[kind]
    target.write_text(field, encoding="utf-8")
    return target


if __name__ == "__main__":
    for scene_kind in SCENES:
        print(build(scene_kind))

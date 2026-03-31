import re
from typing import Dict, Any, List, Tuple

import numpy as np
import matplotlib.pyplot as plt


RAW_TEXT = r"""
Joint: left_hip_pitch_joint
  type       : revolute
  lower      : -2.704
  upper      : 2.556
  soft_lower : -2.441
  soft_upper : 2.293
  effort     : 120.0
  velocity   : 11.936

Joint: left_hip_roll_joint
  type       : revolute
  lower      : -0.235
  upper      : 2.906
  soft_lower : -0.07794999999999996
  soft_upper : 2.7489500000000002
  effort     : 120.0
  velocity   : 11.936

Joint: left_hip_yaw_joint
  type       : revolute
  lower      : -1.684
  upper      : 3.43
  soft_lower : -1.4282999999999997
  soft_upper : 3.1743
  effort     : 120.0
  velocity   : 11.936

Joint: left_knee_joint
  type       : revolute
  lower      : 0.0
  upper      : 2.4073
  soft_lower : 0.12036500000000006
  soft_upper : 2.286935
  effort     : 120.0
  velocity   : 11.936

Joint: left_ankle_pitch_joint
  type       : revolute
  lower      : -0.803
  upper      : 0.453
  soft_lower : -0.7402000000000001
  soft_upper : 0.3902
  effort     : 36.0
  velocity   : 13.087

Joint: left_ankle_roll_joint
  type       : revolute
  lower      : -0.262
  upper      : 0.262
  soft_lower : -0.2358
  soft_upper : 0.2358
  effort     : 24.0
  velocity   : 15.077

Joint: right_hip_pitch_joint
  type       : revolute
  lower      : -2.704
  upper      : 2.556
  soft_lower : -2.441
  soft_upper : 2.293
  effort     : 120.0
  velocity   : 11.936

Joint: right_hip_roll_joint
  type       : revolute
  lower      : -2.906
  upper      : 0.235
  soft_lower : -2.7489500000000002
  soft_upper : 0.07794999999999996
  effort     : 120.0
  velocity   : 11.936

Joint: right_hip_yaw_joint
  type       : revolute
  lower      : -3.43
  upper      : 1.684
  soft_lower : -3.1743
  soft_upper : 1.4282999999999997
  effort     : 120.0
  velocity   : 11.936

Joint: right_knee_joint
  type       : revolute
  lower      : 0.0
  upper      : 2.4073
  soft_lower : 0.12036500000000006
  soft_upper : 2.286935
  effort     : 120.0
  velocity   : 11.936

Joint: right_ankle_pitch_joint
  type       : revolute
  lower      : -0.803
  upper      : 0.453
  soft_lower : -0.7402000000000001
  soft_upper : 0.3902
  effort     : 36.0
  velocity   : 13.088

Joint: right_ankle_roll_joint
  type       : revolute
  lower      : -0.2625
  upper      : 0.2625
  soft_lower : -0.23625000000000002
  soft_upper : 0.23625000000000002
  effort     : 24.0
  velocity   : 15.077

Joint: waist_yaw_joint
  type       : revolute
  lower      : -3.43
  upper      : 2.382
  soft_lower : -3.1394
  soft_upper : 2.0914
  effort     : 120.0
  velocity   : 11.936

Joint: waist_pitch_joint
  type       : revolute
  lower      : -0.314
  upper      : 0.314
  soft_lower : -0.2826
  soft_upper : 0.2826
  effort     : 48.0
  velocity   : 13.088

Joint: waist_roll_joint
  type       : revolute
  lower      : -0.488
  upper      : 0.488
  soft_lower : -0.4392
  soft_upper : 0.4392
  effort     : 48.0
  velocity   : 13.088

Joint: imu_in_torso_joint
  type       : fixed
  lower      : None
  upper      : None
  soft_lower : None
  soft_upper : None
  effort     : None
  velocity   : None

Joint: left_shoulder_pitch_joint
  type       : revolute
  lower      : -3.08
  upper      : 2.04
  soft_lower : -2.8240000000000003
  soft_upper : 1.7840000000000003
  effort     : 36.0
  velocity   : 13.088

Joint: left_shoulder_roll_joint
  type       : revolute
  lower      : -0.061
  upper      : 2.993
  soft_lower : 0.09170000000000011
  soft_upper : 2.8403
  effort     : 36.0
  velocity   : 13.088

Joint: left_shoulder_yaw_joint
  type       : revolute
  lower      : -2.556
  upper      : 2.556
  soft_lower : -2.3004000000000002
  soft_upper : 2.3004000000000002
  effort     : 24.0
  velocity   : 15.077

Joint: left_elbow_joint
  type       : revolute
  lower      : -2.3556
  upper      : 0.0
  soft_lower : -2.23782
  soft_upper : -0.11778
  effort     : 24.0
  velocity   : 15.077

Joint: left_wrist_yaw_joint
  type       : revolute
  lower      : -2.556
  upper      : 2.556
  soft_lower : -2.3004000000000002
  soft_upper : 2.3004000000000002
  effort     : 24.0
  velocity   : 15.077

Joint: left_wrist_pitch_joint
  type       : revolute
  lower      : -0.558
  upper      : 0.558
  soft_lower : -0.5022000000000001
  soft_upper : 0.5022000000000001
  effort     : 4.8
  velocity   : 4.188

Joint: left_wrist_roll_joint
  type       : revolute
  lower      : -1.571
  upper      : 0.724
  soft_lower : -1.45625
  soft_upper : 0.6092500000000001
  effort     : 4.8
  velocity   : 4.188

Joint: right_shoulder_pitch_joint
  type       : revolute
  lower      : -3.08
  upper      : 2.04
  soft_lower : -2.8240000000000003
  soft_upper : 1.7840000000000003
  effort     : 36.0
  velocity   : 13.088

Joint: right_shoulder_roll_joint
  type       : revolute
  lower      : -2.993
  upper      : 0.061
  soft_lower : -2.8403
  soft_upper : -0.09170000000000011
  effort     : 36.0
  velocity   : 13.088

Joint: right_shoulder_yaw_joint
  type       : revolute
  lower      : -2.556
  upper      : 2.556
  soft_lower : -2.3004000000000002
  soft_upper : 2.3004000000000002
  effort     : 24.0
  velocity   : 15.077

Joint: right_elbow_joint
  type       : revolute
  lower      : -2.3556
  upper      : 0.0
  soft_lower : -2.23782
  soft_upper : -0.11778
  effort     : 24.0
  velocity   : 15.077

Joint: right_wrist_yaw_joint
  type       : revolute
  lower      : -2.556
  upper      : 2.556
  soft_lower : -2.3004000000000002
  soft_upper : 2.3004000000000002
  effort     : 24.0
  velocity   : 15.077

Joint: right_wrist_pitch_joint
  type       : revolute
  lower      : -0.558
  upper      : 0.558
  soft_lower : -0.5022000000000001
  soft_upper : 0.5022000000000001
  effort     : 4.8
  velocity   : 4.188

Joint: right_wrist_roll_joint
  type       : revolute
  lower      : -0.724
  upper      : 1.571
  soft_lower : -0.6092500000000001
  soft_upper : 1.45625
  effort     : 4.8
  velocity   : 4.188

Joint: head_yaw_joint
  type       : revolute
  lower      : -0.366
  upper      : 0.366
  soft_lower : -0.3294
  soft_upper : 0.3294
  effort     : 2.6
  velocity   : 6.019

Joint: head_pitch_joint
  type       : revolute
  lower      : -0.3838
  upper      : 0.3838
  soft_lower : -0.34542
  soft_upper : 0.34542
  effort     : 0.6
  velocity   : 6.28
"""


def parse_value(text: str):
    text = text.strip()
    if text == "None":
        return None
    return float(text)


def parse_joint_text(raw_text: str) -> Dict[str, Dict[str, Any]]:
    blocks = re.split(r"\n\s*\n", raw_text.strip())
    data: Dict[str, Dict[str, Any]] = {}

    for block in blocks:
        lines = [line.rstrip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue

        m = re.match(r"Joint:\s*(.+)", lines[0])
        if not m:
            continue

        joint_name = m.group(1).strip()
        info: Dict[str, Any] = {}

        for line in lines[1:]:
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()

            if key == "type":
                info[key] = value
            else:
                info[key] = parse_value(value)

        data[joint_name] = info

    return data


def filter_revolute_joints(joint_data: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    result = {}
    for joint, info in joint_data.items():
        if info.get("type") != "revolute":
            continue
        if info.get("lower") is None or info.get("upper") is None:
            continue
        result[joint] = info
    return result


def short_name(name: str) -> str:
    return (
        name.replace("_joint", "")
        .replace("left_", "L_")
        .replace("right_", "R_")
    )


def joint_sort_key(name: str) -> Tuple[int, str]:
    order_prefix = [
        "left_hip", "left_knee", "left_ankle",
        "right_hip", "right_knee", "right_ankle",
        "waist",
        "left_shoulder", "left_elbow", "left_wrist",
        "right_shoulder", "right_elbow", "right_wrist",
        "head",
    ]
    for i, prefix in enumerate(order_prefix):
        if name.startswith(prefix):
            return (i, name)
    return (999, name)


def setup_style():
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def plot_vertical_joint_ranges(joint_data: Dict[str, Dict[str, Any]]):
    joints = sorted(joint_data.keys(), key=joint_sort_key)
    labels = [short_name(j) for j in joints]
    x = np.arange(len(joints))

    lower = np.array([joint_data[j]["lower"] for j in joints], dtype=float)
    upper = np.array([joint_data[j]["upper"] for j in joints], dtype=float)
    soft_lower = np.array([joint_data[j]["soft_lower"] for j in joints], dtype=float)
    soft_upper = np.array([joint_data[j]["soft_upper"] for j in joints], dtype=float)
    mid = (soft_lower + soft_upper) / 2.0

    fig, ax = plt.subplots(figsize=(16, 7))

    # hard limit: 细线
    ax.vlines(x, lower, upper, linewidth=2, alpha=0.45, label="hard limit")

    # soft limit: 粗线
    ax.vlines(x, soft_lower, soft_upper, linewidth=6, alpha=0.95, label="soft limit")

    # midpoint
    ax.scatter(x, mid, s=18, zorder=3, label="soft midpoint")

    ax.axhline(0.0, linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=65, ha="right")
    ax.set_ylabel("Joint angle (rad)")
    ax.set_title("Joint Hard / Soft Limits")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    plt.tight_layout()


def plot_vertical_effort(joint_data: Dict[str, Dict[str, Any]]):
    joints = sorted(joint_data.keys(), key=joint_sort_key)
    labels = [short_name(j) for j in joints]
    x = np.arange(len(joints))
    effort = np.array([joint_data[j]["effort"] for j in joints], dtype=float)

    fig, ax = plt.subplots(figsize=(16, 5))
    ax.bar(x, effort, width=0.7, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=65, ha="right")
    ax.set_ylabel("Max effort / torque")
    ax.set_title("Joint Effort Limits")
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()


def plot_vertical_velocity(joint_data: Dict[str, Dict[str, Any]]):
    joints = sorted(joint_data.keys(), key=joint_sort_key)
    labels = [short_name(j) for j in joints]
    x = np.arange(len(joints))
    velocity = np.array([joint_data[j]["velocity"] for j in joints], dtype=float)

    fig, ax = plt.subplots(figsize=(16, 5))
    ax.bar(x, velocity, width=0.7, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=65, ha="right")
    ax.set_ylabel("Max velocity (rad/s)")
    ax.set_title("Joint Velocity Limits")
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()


def build_left_right_pairs(joint_data: Dict[str, Dict[str, Any]]) -> List[Tuple[str, str]]:
    pairs = []
    left_joints = [j for j in joint_data if j.startswith("left_")]
    for left_joint in sorted(left_joints, key=joint_sort_key):
        right_joint = left_joint.replace("left_", "right_", 1)
        if right_joint in joint_data:
            pairs.append((left_joint, right_joint))
    return pairs


def plot_vertical_left_right_symmetry(joint_data: Dict[str, Dict[str, Any]]):
    pairs = build_left_right_pairs(joint_data)
    if not pairs:
        return

    labels = [short_name(l).replace("L_", "") for l, _ in pairs]
    x = np.arange(len(pairs))

    left_soft_lower = np.array([joint_data[l]["soft_lower"] for l, _ in pairs], dtype=float)
    left_soft_upper = np.array([joint_data[l]["soft_upper"] for l, _ in pairs], dtype=float)
    right_soft_lower = np.array([joint_data[r]["soft_lower"] for _, r in pairs], dtype=float)
    right_soft_upper = np.array([joint_data[r]["soft_upper"] for _, r in pairs], dtype=float)

    left_mid = (left_soft_lower + left_soft_upper) / 2.0
    right_mid = (right_soft_lower + right_soft_upper) / 2.0

    fig, ax = plt.subplots(figsize=(14, 6))

    # 左右稍微错开
    dx = 0.12
    ax.vlines(x - dx, left_soft_lower, left_soft_upper, linewidth=5, alpha=0.9, label="left soft")
    ax.vlines(x + dx, right_soft_lower, right_soft_upper, linewidth=5, alpha=0.9, label="right soft")
    ax.scatter(x - dx, left_mid, s=18, zorder=3)
    ax.scatter(x + dx, right_mid, s=18, zorder=3)

    ax.axhline(0.0, linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Joint angle (rad)")
    ax.set_title("Left / Right Soft Limit Comparison")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    plt.tight_layout()


def main():
    setup_style()
    parsed = parse_joint_text(RAW_TEXT)
    joint_data = filter_revolute_joints(parsed)

    plot_vertical_joint_ranges(joint_data)
    plot_vertical_effort(joint_data)
    plot_vertical_velocity(joint_data)
    plot_vertical_left_right_symmetry(joint_data)

    plt.show()


if __name__ == "__main__":
    main()
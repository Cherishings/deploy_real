#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
============================================================
X2 actuator_net 数据采集脚本
============================================================
1. 启动脚本后，读取 yaml 配置：
   - default_angles
   - kps
   - kds

2. 检查每个腿关节 default_angles 是否在 soft limit 内。
   如果超限，程序直接报错退出。

3. 创建 ROS2 publisher / subscriber：
   - 订阅腿/腰/手臂状态
   - 发布腿/腰/手臂控制命令

4. 机器人先从当前姿态平滑插值到 default_angles。

5. 到默认位姿后暂停，等待你在终端按 Enter。

6. 开始采集：
   - 一次只激励一个腿关节
   - 其余腿关节保持 default_angles
   - 腰和手臂保持零位
   - 激励信号默认是 sine，也支持 step

7. 每个控制周期都记录 CSV：
   - init_measured_position
   - desired_position
   - actual_position
   - desired_delta_from_init
   - actual_delta_from_init
   - actual_velocity
   - actual_effort
   - stiffness / damping
   - soft_lower / soft_upper
   - effort_limit / velocity_limit
   - amplitude_ratio / period / frequency

8. 每个 segment 结束后：
   - 回到默认位姿
   - 保持 hold_between_segments 秒
   - 再开始下一段

9. 全部结束后：
   - flush CSV
   - 保持默认位姿
   - 等待 Ctrl+C 退出

command：
python collect_actuator_dataset.py \
  --config ./configs/x2_legs_only.yaml \
  --output ./actuator_data.csv \
  --signal-type sine \
  --amplitude-ratios 0.7,0.85 \
  --periods 2,4,6 \
  --segment-duration 12 \
  --hold-between-segments 1.5 \
  --start-joint 0 \
  --end-joint 11

python collect_actuator_dataset.py \
  --config ./configs/x2_legs_only.yaml \
  --output ./actuator_data_eval.csv \
  --signal-type sine \
  --amplitude-ratios 0.6,0.8 \
  --periods 3,5 \
  --segment-duration 12 \
  --hold-between-segments 1.5 \
  --start-joint 0 \
  --end-joint 11

"""

import os
import csv
import time
import argparse
from math import sin, pi
from dataclasses import dataclass
from enum import Enum, auto
from threading import Lock, Thread
from typing import Dict, List, Optional

import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from aimdk_msgs.msg import JointCommand, JointCommandArray, JointStateArray


# ============================================================
# QoS
# ============================================================

subscriber_qos = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
    durability=DurabilityPolicy.VOLATILE,
)

publisher_qos = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
    durability=DurabilityPolicy.VOLATILE,
)


# ============================================================
# Joint definitions
# ============================================================

LEG_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]

WAIST_JOINT_NAMES = [
    "waist_yaw_joint",
    "waist_pitch_joint",
    "waist_roll_joint",
]

ARM_JOINT_NAMES = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_yaw_joint",
    "left_wrist_pitch_joint",
    "left_wrist_roll_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_yaw_joint",
    "right_wrist_pitch_joint",
    "right_wrist_roll_joint",
]

_WAIST_KPS = [200.0, 200.0, 200.0]
_WAIST_KDS = [10.0, 10.0, 10.0]
_ARM_KPS = [20.0] * len(ARM_JOINT_NAMES)
_ARM_KDS = [2.0] * len(ARM_JOINT_NAMES)

WAIST_KPS = np.array(_WAIST_KPS, dtype=np.float32)
WAIST_KDS = np.array(_WAIST_KDS, dtype=np.float32)
ARM_KPS = np.array(_ARM_KPS, dtype=np.float32)
ARM_KDS = np.array(_ARM_KDS, dtype=np.float32)


# ============================================================
# 关节限位 / 软限位 / 力矩上限 / 速度上限
# ============================================================

JOINT_LIMITS = {
    "left_hip_pitch_joint": {"lower": -2.704, "upper": 2.556, "soft_lower": -2.441, "soft_upper": 2.293, "effort": 120.0, "velocity": 11.936},
    "left_hip_roll_joint": {"lower": -0.235, "upper": 2.906, "soft_lower": -0.07794999999999996, "soft_upper": 2.7489500000000002, "effort": 120.0, "velocity": 11.936},
    "left_hip_yaw_joint": {"lower": -1.684, "upper": 3.43, "soft_lower": -1.4282999999999997, "soft_upper": 3.1743, "effort": 120.0, "velocity": 11.936},
    "left_knee_joint": {"lower": 0.0, "upper": 2.4073, "soft_lower": 0.12036500000000006, "soft_upper": 2.286935, "effort": 120.0, "velocity": 11.936},
    "left_ankle_pitch_joint": {"lower": -0.803, "upper": 0.453, "soft_lower": -0.7402000000000001, "soft_upper": 0.3902, "effort": 36.0, "velocity": 13.087},
    "left_ankle_roll_joint": {"lower": -0.262, "upper": 0.262, "soft_lower": -0.2358, "soft_upper": 0.2358, "effort": 24.0, "velocity": 15.077},
    "right_hip_pitch_joint": {"lower": -2.704, "upper": 2.556, "soft_lower": -2.441, "soft_upper": 2.293, "effort": 120.0, "velocity": 11.936},
    "right_hip_roll_joint": {"lower": -2.906, "upper": 0.235, "soft_lower": -2.7489500000000002, "soft_upper": 0.07794999999999996, "effort": 120.0, "velocity": 11.936},
    "right_hip_yaw_joint": {"lower": -3.43, "upper": 1.684, "soft_lower": -3.1743, "soft_upper": 1.4282999999999997, "effort": 120.0, "velocity": 11.936},
    "right_knee_joint": {"lower": 0.0, "upper": 2.4073, "soft_lower": 0.12036500000000006, "soft_upper": 2.286935, "effort": 120.0, "velocity": 11.936},
    "right_ankle_pitch_joint": {"lower": -0.803, "upper": 0.453, "soft_lower": -0.7402000000000001, "soft_upper": 0.3902, "effort": 36.0, "velocity": 13.088},
    "right_ankle_roll_joint": {"lower": -0.2625, "upper": 0.2625, "soft_lower": -0.23625000000000002, "soft_upper": 0.23625000000000002, "effort": 24.0, "velocity": 15.077},
    "waist_yaw_joint": {"lower": -3.43, "upper": 2.382, "soft_lower": -3.1394, "soft_upper": 2.0914, "effort": 120.0, "velocity": 11.936},
    "waist_pitch_joint": {"lower": -0.314, "upper": 0.314, "soft_lower": -0.2826, "soft_upper": 0.2826, "effort": 48.0, "velocity": 13.088},
    "waist_roll_joint": {"lower": -0.488, "upper": 0.488, "soft_lower": -0.4392, "soft_upper": 0.4392, "effort": 48.0, "velocity": 13.088},
    "left_shoulder_pitch_joint": {"lower": -3.08, "upper": 2.04, "soft_lower": -2.8240000000000003, "soft_upper": 1.7840000000000003, "effort": 36.0, "velocity": 13.088},
    "left_shoulder_roll_joint": {"lower": -0.061, "upper": 2.993, "soft_lower": 0.09170000000000011, "soft_upper": 2.8403, "effort": 36.0, "velocity": 13.088},
    "left_shoulder_yaw_joint": {"lower": -2.556, "upper": 2.556, "soft_lower": -2.3004000000000002, "soft_upper": 2.3004000000000002, "effort": 24.0, "velocity": 15.077},
    "left_elbow_joint": {"lower": -2.3556, "upper": 0.0, "soft_lower": -2.23782, "soft_upper": -0.11778, "effort": 24.0, "velocity": 15.077},
    "left_wrist_yaw_joint": {"lower": -2.556, "upper": 2.556, "soft_lower": -2.3004000000000002, "soft_upper": 2.3004000000000002, "effort": 24.0, "velocity": 15.077},
    "left_wrist_pitch_joint": {"lower": -0.558, "upper": 0.558, "soft_lower": -0.5022000000000001, "soft_upper": 0.5022000000000001, "effort": 4.8, "velocity": 4.188},
    "left_wrist_roll_joint": {"lower": -1.571, "upper": 0.724, "soft_lower": -1.45625, "soft_upper": 0.6092500000000001, "effort": 4.8, "velocity": 4.188},
    "right_shoulder_pitch_joint": {"lower": -3.08, "upper": 2.04, "soft_lower": -2.8240000000000003, "soft_upper": 1.7840000000000003, "effort": 36.0, "velocity": 13.088},
    "right_shoulder_roll_joint": {"lower": -2.993, "upper": 0.061, "soft_lower": -2.8403, "soft_upper": -0.09170000000000011, "effort": 36.0, "velocity": 13.088},
    "right_shoulder_yaw_joint": {"lower": -2.556, "upper": 2.556, "soft_lower": -2.3004000000000002, "soft_upper": 2.3004000000000002, "effort": 24.0, "velocity": 15.077},
    "right_elbow_joint": {"lower": -2.3556, "upper": 0.0, "soft_lower": -2.23782, "soft_upper": -0.11778, "effort": 24.0, "velocity": 15.077},
    "right_wrist_yaw_joint": {"lower": -2.556, "upper": 2.556, "soft_lower": -2.3004000000000002, "soft_upper": 2.3004000000000002, "effort": 24.0, "velocity": 15.077},
    "right_wrist_pitch_joint": {"lower": -0.558, "upper": 0.558, "soft_lower": -0.5022000000000001, "soft_upper": 0.5022000000000001, "effort": 4.8, "velocity": 4.188},
    "right_wrist_roll_joint": {"lower": -0.724, "upper": 1.571, "soft_lower": -0.6092500000000001, "soft_upper": 1.45625, "effort": 4.8, "velocity": 4.188},
    "head_yaw_joint": {"lower": -0.366, "upper": 0.366, "soft_lower": -0.3294, "soft_upper": 0.3294, "effort": 2.6, "velocity": 6.019},
    "head_pitch_joint": {"lower": -0.3838, "upper": 0.3838, "soft_lower": -0.34542, "soft_upper": 0.34542, "effort": 0.6, "velocity": 6.28},
}


# ============================================================
# Helpers
# ============================================================

class State(Enum):
    INIT = auto()
    WAITING = auto()
    COLLECTING = auto()
    FINISHED = auto()


@dataclass
class ExcitationSegment:
    joint_index: int
    signal_type: str
    amplitude: float
    amplitude_ratio: float
    frequency: float
    period: float
    duration: float
    bias: float


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def require_soft_limits(joint_name: str):
    info = JOINT_LIMITS.get(joint_name)
    if info is None:
        raise KeyError(f"Joint '{joint_name}' not found in JOINT_LIMITS")
    if info["soft_lower"] is None or info["soft_upper"] is None:
        raise ValueError(f"Joint '{joint_name}' has no valid soft limits")
    return info


# ============================================================
# Main node
# ============================================================

class ActuatorDatasetCollector(Node):
    def __init__(self, cfg: dict, args):
        super().__init__("x2_actuator_dataset_collector")
        self.lock = Lock()

        # ---- config ----
        self.default_angles = np.array(cfg["default_angles"], dtype=np.float32)
        self.kps = np.array(cfg["kps"], dtype=np.float32)
        self.kds = np.array(cfg["kds"], dtype=np.float32)

        if len(self.default_angles) != len(LEG_JOINT_NAMES):
            raise ValueError(f"default_angles length must be {len(LEG_JOINT_NAMES)}")
        if len(self.kps) != len(LEG_JOINT_NAMES):
            raise ValueError(f"kps length must be {len(LEG_JOINT_NAMES)}")
        if len(self.kds) != len(LEG_JOINT_NAMES):
            raise ValueError(f"kds length must be {len(LEG_JOINT_NAMES)}")

        self.control_hz = float(args.control_hz if args.control_hz is not None else cfg.get("control_hz", 500.0))
        self.control_dt = 1.0 / self.control_hz

        self.init_duration = float(args.init_duration)
        self.init_steps = max(1, int(self.init_duration * self.control_hz))

        self.signal_type = args.signal_type
        self.segment_duration = float(args.segment_duration)
        self.hold_between_segments = float(args.hold_between_segments)

        self.amplitude_ratios = [float(x) for x in args.amplitude_ratios.split(",")]
        self.periods = [float(x) for x in args.periods.split(",")]
        self.sine_frequencies = [1.0 / p for p in self.periods]

        for r in self.amplitude_ratios:
            if not (0.0 < r <= 1.0):
                raise ValueError(f"amplitude ratio must be in (0, 1], got {r}")

        for p in self.periods:
            if p <= 0.0:
                raise ValueError(f"period must be > 0, got {p}")

        self.output_csv = args.output
        self.start_joint = max(0, int(args.start_joint))
        self.end_joint = min(len(LEG_JOINT_NAMES) - 1, int(args.end_joint))

        # ---- runtime buffers ----
        self._joint_pos: Dict[str, float] = {}
        self._joint_vel: Dict[str, float] = {}
        self._joint_eff: Dict[str, float] = {}
        self._init_measured_pos: Dict[str, float] = {}

        self._state = State.INIT
        self._init_start_q: Optional[np.ndarray] = None
        self._init_step_cnt = 0

        self._validate_default_angles()
        self._segments = self._build_segments()
        self._current_segment_idx = -1
        self._segment_start_time: Optional[float] = None
        self._hold_start_time: Optional[float] = None

        # ---- CSV ----
        out_dir = os.path.dirname(self.output_csv)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        self._csv_fp = open(self.output_csv, "w", newline="")
        self._csv_writer = csv.writer(self._csv_fp)
        self._csv_writer.writerow([
            "timestamp",
            "joint_name",
            "joint_index",
            "signal_type",
            "amplitude",
            "amplitude_ratio",
            "frequency",
            "period",
            "bias",
            "init_measured_position",
            "desired_position",
            "actual_position",
            "desired_delta_from_init",
            "actual_delta_from_init",
            "actual_velocity",
            "actual_effort",
            "stiffness",
            "damping",
            "soft_lower",
            "soft_upper",
            "effort_limit",
            "velocity_limit",
        ])

        # ---- ROS pub/sub ----
        self.pub_leg = self.create_publisher(
            JointCommandArray, "/aima/hal/joint/leg/command", publisher_qos
        )
        self.pub_waist = self.create_publisher(
            JointCommandArray, "/aima/hal/joint/waist/command", publisher_qos
        )
        self.pub_arm = self.create_publisher(
            JointCommandArray, "/aima/hal/joint/arm/command", publisher_qos
        )

        self.create_subscription(
            JointStateArray,
            "/aima/hal/joint/leg/state",
            self._cb_joint_state,
            subscriber_qos,
        )
        self.create_subscription(
            JointStateArray,
            "/aima/hal/joint/waist/state",
            self._cb_joint_state,
            subscriber_qos,
        )
        self.create_subscription(
            JointStateArray,
            "/aima/hal/joint/arm/state",
            self._cb_joint_state,
            subscriber_qos,
        )

        self.create_timer(self.control_dt, self.control_step)

        self.get_logger().info(f"Actuator collector started at {self.control_hz:.1f} Hz")
        self.get_logger().info(f"Output CSV: {self.output_csv}")
        self.get_logger().info(f"Signal type: {self.signal_type}")
        self.get_logger().info(f"Joint range: [{self.start_joint}, {self.end_joint}]")
        self.get_logger().info(f"Amplitude ratios: {self.amplitude_ratios}")
        self.get_logger().info(f"Periods: {self.periods}")
        self.get_logger().info(f"Total segments: {len(self._segments)}")

    # ============================================================
    # validation
    # ============================================================

    def _validate_default_angles(self):
        for i, joint_name in enumerate(LEG_JOINT_NAMES):
            info = require_soft_limits(joint_name)
            q0 = float(self.default_angles[i])
            lo = float(info["soft_lower"])
            hi = float(info["soft_upper"])
            if not (lo <= q0 <= hi):
                raise ValueError(
                    f"default_angles[{i}] for '{joint_name}' = {q0} "
                    f"is outside soft range [{lo}, {hi}]"
                )

    # ============================================================
    # callbacks
    # ============================================================

    def _cb_joint_state(self, msg: JointStateArray):
        with self.lock:
            for j in msg.joints:
                self._joint_pos[j.name] = j.position
                self._joint_vel[j.name] = j.velocity
                self._joint_eff[j.name] = j.effort

    def _capture_initial_measured_positions(self):
        with self.lock:
            for i, joint_name in enumerate(LEG_JOINT_NAMES):
                self._init_measured_pos[joint_name] = float(
                    self._joint_pos.get(joint_name, self.default_angles[i])
                )

        self.get_logger().info("Captured initial measured joint positions for dataset collection.")

    # ============================================================
    # segment builder
    # ============================================================

    def _build_segments(self) -> List[ExcitationSegment]:
        segments: List[ExcitationSegment] = []

        for joint_idx in range(self.start_joint, self.end_joint + 1):
            joint_name = LEG_JOINT_NAMES[joint_idx]
            info = require_soft_limits(joint_name)
            bias = float(self.default_angles[joint_idx])

            if not (info["soft_lower"] <= bias <= info["soft_upper"]):
                raise ValueError(
                    f"Bias/default angle of {joint_name} = {bias} is outside "
                    f"soft limit [{info['soft_lower']}, {info['soft_upper']}]"
                )

            left_room = bias - info["soft_lower"]
            right_room = info["soft_upper"] - bias
            symmetric_room = min(left_room, right_room)

            if symmetric_room <= 0.0:
                raise ValueError(
                    f"{joint_name}: no symmetric room around bias={bias}, "
                    f"soft=[{info['soft_lower']}, {info['soft_upper']}]"
                )

            if self.signal_type == "sine":
                for ratio in self.amplitude_ratios:
                    amp = ratio * symmetric_room
                    for period in self.periods:
                        freq = 1.0 / period
                        segments.append(
                            ExcitationSegment(
                                joint_index=joint_idx,
                                signal_type="sine",
                                amplitude=amp,
                                amplitude_ratio=ratio,
                                frequency=freq,
                                period=period,
                                duration=self.segment_duration,
                                bias=bias,
                            )
                        )
            elif self.signal_type == "step":
                for ratio in self.amplitude_ratios:
                    amp = ratio * symmetric_room

                    segments.append(
                        ExcitationSegment(
                            joint_index=joint_idx,
                            signal_type="step",
                            amplitude=amp,
                            amplitude_ratio=ratio,
                            frequency=0.0,
                            period=0.0,
                            duration=self.segment_duration,
                            bias=bias,
                        )
                    )
                    segments.append(
                        ExcitationSegment(
                            joint_index=joint_idx,
                            signal_type="step",
                            amplitude=-amp,
                            amplitude_ratio=ratio,
                            frequency=0.0,
                            period=0.0,
                            duration=self.segment_duration,
                            bias=bias,
                        )
                    )
            else:
                raise ValueError(f"Unsupported signal_type: {self.signal_type}")

        return segments

    # ============================================================
    # main control
    # ============================================================

    def control_step(self):
        if self._state == State.INIT:
            self._step_init()
        elif self._state == State.WAITING:
            self._hold_pose(self.default_angles)
        elif self._state == State.COLLECTING:
            self._step_collecting()
        elif self._state == State.FINISHED:
            self._hold_pose(self.default_angles)

    def _step_init(self):
        with self.lock:
            if self._init_start_q is None:
                self._init_start_q = np.array(
                    [self._joint_pos.get(name, self.default_angles[i])
                     for i, name in enumerate(LEG_JOINT_NAMES)],
                    dtype=np.float32,
                )

        self._init_step_cnt += 1
        alpha = min(self._init_step_cnt / self.init_steps, 1.0)
        target = (1.0 - alpha) * self._init_start_q + alpha * self.default_angles

        for i, joint_name in enumerate(LEG_JOINT_NAMES):
            info = require_soft_limits(joint_name)
            target[i] = clamp(float(target[i]), float(info["soft_lower"]), float(info["soft_upper"]))

        self._publish_leg(target)
        self._publish_upper_body()

        if alpha >= 1.0:
            self._state = State.WAITING
            self.get_logger().info(
                "\n====================================================\n"
                "机器人已到达默认位姿。\n"
                "请确认机器人姿态安全（建议吊起/安全支撑）。\n"
                "确认后在终端按 [Enter] 开始采集...\n"
                "===================================================="
            )
            Thread(target=self._wait_for_confirm, daemon=True).start()

    def _wait_for_confirm(self):
        try:
            input()
        except EOFError:
            pass
        self._start_next_segment()

    def _start_next_segment(self):
        if not self._init_measured_pos:
            self._capture_initial_measured_positions()

        self._current_segment_idx += 1

        if self._current_segment_idx >= len(self._segments):
            self._state = State.FINISHED
            self._csv_fp.flush()
            self.get_logger().info("All segments finished.")
            self.get_logger().info(f"Dataset saved to: {self.output_csv}")
            return

        self._segment_start_time = time.time()
        self._hold_start_time = None
        self._state = State.COLLECTING

        seg = self._segments[self._current_segment_idx]
        joint_name = LEG_JOINT_NAMES[seg.joint_index]
        info = require_soft_limits(joint_name)
        init_pos = float(self._init_measured_pos.get(joint_name, self.default_angles[seg.joint_index]))

        self.get_logger().info(
            f"[Segment {self._current_segment_idx + 1}/{len(self._segments)}] "
            f"joint={joint_name}, type={seg.signal_type}, "
            f"amp={seg.amplitude:.4f} rad, ratio={seg.amplitude_ratio:.3f}, "
            f"period={seg.period:.3f} s, freq={seg.frequency:.4f} Hz, "
            f"duration={seg.duration:.1f}s, "
            f"init_measured={init_pos:.6f}, "
            f"soft=[{info['soft_lower']:.4f}, {info['soft_upper']:.4f}], "
            f"effort_limit={info['effort']}, vel_limit={info['velocity']}"
        )

    def _step_collecting(self):
        seg = self._segments[self._current_segment_idx]
        now = time.time()
        elapsed = now - self._segment_start_time

        if elapsed > seg.duration:
            if self._hold_start_time is None:
                self._hold_start_time = now

            self._hold_pose(self.default_angles)

            if now - self._hold_start_time >= self.hold_between_segments:
                self._start_next_segment()
            return

        target = self.default_angles.copy()

        if seg.signal_type == "sine":
            qd = seg.bias + seg.amplitude * sin(2.0 * pi * seg.frequency * elapsed)
        elif seg.signal_type == "step":
            half = seg.duration * 0.5
            qd = seg.bias + (seg.amplitude if elapsed < half else 0.0)
        else:
            qd = seg.bias

        joint_name = LEG_JOINT_NAMES[seg.joint_index]
        info = require_soft_limits(joint_name)

        qd = clamp(qd, float(info["soft_lower"]), float(info["soft_upper"]))
        target[seg.joint_index] = qd

        self._publish_leg(target)
        self._publish_upper_body()

        with self.lock:
            actual_pos = float(self._joint_pos.get(joint_name, self.default_angles[seg.joint_index]))
            actual_vel = float(self._joint_vel.get(joint_name, 0.0))
            actual_eff = float(self._joint_eff.get(joint_name, 0.0))

        init_pos = float(self._init_measured_pos.get(joint_name, self.default_angles[seg.joint_index]))
        desired_delta = float(qd - init_pos)
        actual_delta = float(actual_pos - init_pos)

        self._csv_writer.writerow([
            now,
            joint_name,
            seg.joint_index,
            seg.signal_type,
            seg.amplitude,
            seg.amplitude_ratio,
            seg.frequency,
            seg.period,
            seg.bias,
            init_pos,
            qd,
            actual_pos,
            desired_delta,
            actual_delta,
            actual_vel,
            actual_eff,
            float(self.kps[seg.joint_index]),
            float(self.kds[seg.joint_index]),
            float(info["soft_lower"]),
            float(info["soft_upper"]),
            float(info["effort"]),
            float(info["velocity"]),
        ])

        if int(elapsed / self.control_dt) % 200 == 0:
            self._csv_fp.flush()

    # ============================================================
    # publishers
    # ============================================================

    def _publish_leg(self, target_q: np.ndarray):
        msg = JointCommandArray()
        for i, name in enumerate(LEG_JOINT_NAMES):
            cmd = JointCommand()
            cmd.name = name
            cmd.position = float(target_q[i])
            cmd.velocity = 0.0
            cmd.stiffness = float(self.kps[i])
            cmd.damping = float(self.kds[i])
            cmd.effort = 0.0
            msg.joints.append(cmd)
        self.pub_leg.publish(msg)

    def _hold_pose(self, target_q: np.ndarray):
        safe_target = target_q.copy()
        for i, joint_name in enumerate(LEG_JOINT_NAMES):
            info = require_soft_limits(joint_name)
            safe_target[i] = clamp(
                float(safe_target[i]),
                float(info["soft_lower"]),
                float(info["soft_upper"])
            )

        self._publish_leg(safe_target)
        self._publish_upper_body()

    def _publish_upper_body(self):
        waist_cmds = JointCommandArray()
        arm_cmds = JointCommandArray()

        for i, name in enumerate(WAIST_JOINT_NAMES):
            cmd = JointCommand()
            cmd.name = name
            cmd.position = 0.0
            cmd.velocity = 0.0
            cmd.stiffness = float(WAIST_KPS[i])
            cmd.damping = float(WAIST_KDS[i])
            cmd.effort = 0.0
            waist_cmds.joints.append(cmd)

        for i, name in enumerate(ARM_JOINT_NAMES):
            cmd = JointCommand()
            cmd.name = name
            cmd.position = 0.0
            cmd.velocity = 0.0
            cmd.stiffness = float(ARM_KPS[i])
            cmd.damping = float(ARM_KDS[i])
            cmd.effort = 0.0
            arm_cmds.joints.append(cmd)

        self.pub_waist.publish(waist_cmds)
        self.pub_arm.publish(arm_cmds)

    # ============================================================
    # cleanup
    # ============================================================

    def destroy_node(self):
        try:
            self._csv_fp.flush()
            self._csv_fp.close()
        except Exception:
            pass
        super().destroy_node()


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="./configs/x2_legs_only.yaml",
        help="yaml config path containing default_angles / kps / kds",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./actuator_data.csv",
        help="output csv path",
    )
    parser.add_argument(
        "--signal-type",
        type=str,
        default="sine",
        choices=["sine", "step"],
        help="excitation signal type",
    )
    parser.add_argument(
        "--amplitude-ratios",
        type=str,
        default="0.2,0.35",
        help="comma-separated amplitude ratios w.r.t. symmetric soft-limit room",
    )
    parser.add_argument(
        "--periods",
        type=str,
        default="2,4,6",
        help="comma-separated sine periods in seconds",
    )
    parser.add_argument(
        "--segment-duration",
        type=float,
        default=12.0,
        help="duration of each segment in seconds",
    )
    parser.add_argument(
        "--hold-between-segments",
        type=float,
        default=1.5,
        help="hold default pose between segments",
    )
    parser.add_argument(
        "--init-duration",
        type=float,
        default=3.0,
        help="time to interpolate to default pose",
    )
    parser.add_argument(
        "--control-hz",
        type=float,
        default=None,
        help="override control frequency",
    )
    parser.add_argument(
        "--start-joint",
        type=int,
        default=0,
        help="start joint index in LEG_JOINT_NAMES",
    )
    parser.add_argument(
        "--end-joint",
        type=int,
        default=11,
        help="end joint index in LEG_JOINT_NAMES",
    )
    return parser.parse_args()


def main(args=None):
    cli_args = parse_args()

    with open(cli_args.config, "r") as f:
        cfg = yaml.safe_load(f)

    rclpy.init(args=args)
    node = ActuatorDatasetCollector(cfg, cli_args)

    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
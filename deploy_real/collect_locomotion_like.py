#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import csv
import time
import argparse
from math import sin, pi
from enum import Enum, auto
from threading import Lock, Thread
from typing import Dict, Optional

import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from aimdk_msgs.msg import JointCommand, JointCommandArray, JointStateArray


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


JOINT_LIMITS = {
    "left_hip_pitch_joint": {"soft_lower": -2.441, "soft_upper": 2.293, "effort": 120.0, "velocity": 11.936},
    "left_hip_roll_joint": {"soft_lower": -0.07795, "soft_upper": 2.74895, "effort": 120.0, "velocity": 11.936},
    "left_hip_yaw_joint": {"soft_lower": -1.4283, "soft_upper": 3.1743, "effort": 120.0, "velocity": 11.936},
    "left_knee_joint": {"soft_lower": 0.120365, "soft_upper": 2.286935, "effort": 120.0, "velocity": 11.936},
    "left_ankle_pitch_joint": {"soft_lower": -0.7402, "soft_upper": 0.3902, "effort": 36.0, "velocity": 13.087},
    "left_ankle_roll_joint": {"soft_lower": -0.2358, "soft_upper": 0.2358, "effort": 24.0, "velocity": 15.077},

    "right_hip_pitch_joint": {"soft_lower": -2.441, "soft_upper": 2.293, "effort": 120.0, "velocity": 11.936},
    "right_hip_roll_joint": {"soft_lower": -2.74895, "soft_upper": 0.07795, "effort": 120.0, "velocity": 11.936},
    "right_hip_yaw_joint": {"soft_lower": -3.1743, "soft_upper": 1.4283, "effort": 120.0, "velocity": 11.936},
    "right_knee_joint": {"soft_lower": 0.120365, "soft_upper": 2.286935, "effort": 120.0, "velocity": 11.936},
    "right_ankle_pitch_joint": {"soft_lower": -0.7402, "soft_upper": 0.3902, "effort": 36.0, "velocity": 13.088},
    "right_ankle_roll_joint": {"soft_lower": -0.23625, "soft_upper": 0.23625, "effort": 24.0, "velocity": 15.077},
}


class State(Enum):
    INIT = auto()
    WAITING = auto()
    COLLECTING = auto()
    FINISHED = auto()


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def require_soft_limits(joint_name: str):
    info = JOINT_LIMITS.get(joint_name)
    if info is None:
        raise KeyError(f"Joint '{joint_name}' not found")
    return info


def smooth_swing(u: float) -> float:
    # u in [0, 1], zero at ends, max in middle
    return sin(pi * u)


def smooth_forward(u: float) -> float:
    # -1 -> +1 smoothly over half cycle
    return -np.cos(pi * u)


class LocomotionLikeCollector(Node):
    def __init__(self, cfg: dict, args):
        super().__init__("x2_locomotion_like_collector")
        self.lock = Lock()

        self.default_angles = np.array(cfg["default_angles"], dtype=np.float32)
        self.kps = np.array(cfg["kps"], dtype=np.float32)
        self.kds = np.array(cfg["kds"], dtype=np.float32)

        self.control_hz = float(args.control_hz if args.control_hz is not None else cfg.get("control_hz", 500.0))
        self.control_dt = 1.0 / self.control_hz
        self.init_duration = float(args.init_duration)
        self.init_steps = max(1, int(self.init_duration * self.control_hz))

        self.period = float(args.period)
        self.frequency = 1.0 / self.period
        self.duration = float(args.duration)
        self.hold_between_segments = float(args.hold_between_segments)

        self.hip_ratio = float(args.hip_ratio)
        self.knee_ratio = float(args.knee_ratio)
        self.ankle_ratio = float(args.ankle_ratio)

        self.output_csv = args.output

        self._joint_pos: Dict[str, float] = {}
        self._joint_vel: Dict[str, float] = {}
        self._joint_eff: Dict[str, float] = {}
        self._init_measured_pos: Dict[str, float] = {}

        self._state = State.INIT
        self._init_start_q: Optional[np.ndarray] = None
        self._init_step_cnt = 0
        self._segment_start_time: Optional[float] = None
        self._hold_start_time: Optional[float] = None

        self._validate_default_angles()
        self._joint_symmetric_room = self._compute_joint_symmetric_room()

        out_dir = os.path.dirname(self.output_csv)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        self._csv_fp = open(self.output_csv, "w", newline="")
        self._csv_writer = csv.writer(self._csv_fp)
        self._csv_writer.writerow([
            "timestamp",
            "primitive_name",
            "joint_name",
            "joint_index",
            "signal_type",
            "period",
            "frequency",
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

        self.pub_leg = self.create_publisher(JointCommandArray, "/aima/hal/joint/leg/command", publisher_qos)
        self.pub_waist = self.create_publisher(JointCommandArray, "/aima/hal/joint/waist/command", publisher_qos)
        self.pub_arm = self.create_publisher(JointCommandArray, "/aima/hal/joint/arm/command", publisher_qos)

        self.create_subscription(JointStateArray, "/aima/hal/joint/leg/state", self._cb_joint_state, subscriber_qos)
        self.create_subscription(JointStateArray, "/aima/hal/joint/waist/state", self._cb_joint_state, subscriber_qos)
        self.create_subscription(JointStateArray, "/aima/hal/joint/arm/state", self._cb_joint_state, subscriber_qos)

        self.create_timer(self.control_dt, self.control_step)

        self.get_logger().info(f"Locomotion-like collector started at {self.control_hz:.1f} Hz")
        self.get_logger().info(f"Output CSV: {self.output_csv}")
        self.get_logger().info(f"period={self.period}, duration={self.duration}")
        self.get_logger().info(
            f"hip_ratio={self.hip_ratio}, knee_ratio={self.knee_ratio}, ankle_ratio={self.ankle_ratio}"
        )

    def _validate_default_angles(self):
        for i, joint_name in enumerate(LEG_JOINT_NAMES):
            info = require_soft_limits(joint_name)
            q0 = float(self.default_angles[i])
            if not (float(info["soft_lower"]) <= q0 <= float(info["soft_upper"])):
                raise ValueError(
                    f"default_angles[{i}] for '{joint_name}' = {q0} "
                    f"is outside soft range [{info['soft_lower']}, {info['soft_upper']}]"
                )

    def _compute_joint_symmetric_room(self) -> Dict[str, float]:
        out = {}
        for i, joint_name in enumerate(LEG_JOINT_NAMES):
            info = require_soft_limits(joint_name)
            bias = float(self.default_angles[i])
            left_room = bias - float(info["soft_lower"])
            right_room = float(info["soft_upper"]) - bias
            symmetric_room = min(left_room, right_room)
            if symmetric_room <= 0.0:
                raise ValueError(f"{joint_name} has no symmetric room around default angle")
            out[joint_name] = symmetric_room
        return out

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
        self.get_logger().info("Captured initial measured positions.")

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
                    [self._joint_pos.get(name, self.default_angles[i]) for i, name in enumerate(LEG_JOINT_NAMES)],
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
                "接下来执行更像步态的交替动作：左摆右撑 / 右摆左撑。\n"
                "请务必保证吊起或支撑安全。\n"
                "确认后按 [Enter] 开始采集...\n"
                "===================================================="
            )
            Thread(target=self._wait_for_confirm, daemon=True).start()

    def _wait_for_confirm(self):
        try:
            input()
        except EOFError:
            pass
        self._start_collecting()

    def _start_collecting(self):
        if not self._init_measured_pos:
            self._capture_initial_measured_positions()
        self._segment_start_time = time.time()
        self._hold_start_time = None
        self._state = State.COLLECTING
        self.get_logger().info("Start locomotion-like collection.")

    def _air_walk_target(self, elapsed: float) -> np.ndarray:
        target = self.default_angles.copy()

        phi = 2.0 * pi * self.frequency * elapsed

        li_hp = LEG_JOINT_NAMES.index("left_hip_pitch_joint")
        li_kn = LEG_JOINT_NAMES.index("left_knee_joint")
        li_ap = LEG_JOINT_NAMES.index("left_ankle_pitch_joint")
        ri_hp = LEG_JOINT_NAMES.index("right_hip_pitch_joint")
        ri_kn = LEG_JOINT_NAMES.index("right_knee_joint")
        ri_ap = LEG_JOINT_NAMES.index("right_ankle_pitch_joint")

        l_hip_amp = self.hip_ratio * self._joint_symmetric_room["left_hip_pitch_joint"]
        l_knee_amp = self.knee_ratio * self._joint_symmetric_room["left_knee_joint"]
        l_ankle_amp = self.ankle_ratio * self._joint_symmetric_room["left_ankle_pitch_joint"]

        r_hip_amp = self.hip_ratio * self._joint_symmetric_room["right_hip_pitch_joint"]
        r_knee_amp = self.knee_ratio * self._joint_symmetric_room["right_knee_joint"]
        r_ankle_amp = self.ankle_ratio * self._joint_symmetric_room["right_ankle_pitch_joint"]

        l_s = sin(phi)
        r_s = sin(phi + pi)

        # 更平滑的“只在摆动相屈膝”
        l_k = max(0.0, l_s) ** 2
        r_k = max(0.0, r_s) ** 2

        target[li_hp] = float(self.default_angles[li_hp]) + 0.6 * l_hip_amp * l_s
        target[li_kn] = float(self.default_angles[li_kn]) + 0.9 * l_knee_amp * l_k
        target[li_ap] = float(self.default_angles[li_ap]) - 0.35 * l_ankle_amp * l_s

        target[ri_hp] = float(self.default_angles[ri_hp]) + 0.6 * r_hip_amp * r_s
        target[ri_kn] = float(self.default_angles[ri_kn]) + 0.9 * r_knee_amp * r_k
        target[ri_ap] = float(self.default_angles[ri_ap]) - 0.35 * r_ankle_amp * r_s

        for i, joint_name in enumerate(LEG_JOINT_NAMES):
            info = require_soft_limits(joint_name)
            target[i] = clamp(
                float(target[i]),
                float(info["soft_lower"]),
                float(info["soft_upper"])
            )

        return target

    def _step_collecting(self):
        now = time.time()
        elapsed = now - self._segment_start_time

        if elapsed > self.duration:
            if self._hold_start_time is None:
                self._hold_start_time = now

            self._hold_pose(self.default_angles)

            if now - self._hold_start_time >= self.hold_between_segments:
                self._state = State.FINISHED
                self._csv_fp.flush()
                self.get_logger().info(f"Collection finished. Dataset saved to: {self.output_csv}")
            return

        target = self._air_walk_target(elapsed)

        self._publish_leg(target)
        self._publish_upper_body()

        for i, joint_name in enumerate(LEG_JOINT_NAMES):
            info = require_soft_limits(joint_name)

            with self.lock:
                actual_pos = float(self._joint_pos.get(joint_name, self.default_angles[i]))
                actual_vel = float(self._joint_vel.get(joint_name, 0.0))
                actual_eff = float(self._joint_eff.get(joint_name, 0.0))

            init_pos = float(self._init_measured_pos.get(joint_name, self.default_angles[i]))
            desired_pos = float(target[i])
            desired_delta = float(desired_pos - init_pos)
            actual_delta = float(actual_pos - init_pos)

            self._csv_writer.writerow([
                now,
                "air_walk",
                joint_name,
                i,
                "air_walk",
                self.period,
                self.frequency,
                init_pos,
                desired_pos,
                actual_pos,
                desired_delta,
                actual_delta,
                actual_vel,
                actual_eff,
                float(self.kps[i]),
                float(self.kds[i]),
                float(info["soft_lower"]),
                float(info["soft_upper"]),
                float(info["effort"]),
                float(info["velocity"]),
            ])

        if int(elapsed / self.control_dt) % 200 == 0:
            self._csv_fp.flush()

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
            safe_target[i] = clamp(float(safe_target[i]), float(info["soft_lower"]), float(info["soft_upper"]))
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

    def destroy_node(self):
        try:
            self._csv_fp.flush()
            self._csv_fp.close()
        except Exception:
            pass
        super().destroy_node()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="./configs/x2_legs_only.yaml")
    parser.add_argument("--output", type=str, default="./actuator_data_locomotion_like.csv")
    parser.add_argument("--period", type=float, default=3.0)
    parser.add_argument("--duration", type=float, default=24.0)
    parser.add_argument("--hip-ratio", type=float, default=0.22)
    parser.add_argument("--knee-ratio", type=float, default=0.30)
    parser.add_argument("--ankle-ratio", type=float, default=0.18)
    parser.add_argument("--hold-between-segments", type=float, default=1.5)
    parser.add_argument("--init-duration", type=float, default=3.0)
    parser.add_argument("--control-hz", type=float, default=None)
    return parser.parse_args()


def main(args=None):
    cli_args = parse_args()

    with open(cli_args.config, "r") as f:
        cfg = yaml.safe_load(f)

    rclpy.init(args=args)
    node = LocomotionLikeCollector(cfg, cli_args)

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
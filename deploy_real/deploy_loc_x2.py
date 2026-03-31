#!/usr/bin/env python3
"""
X2 Legs-Only 行走策略 真机部署脚本 (TorchScript LSTM 版本)

推理逻辑完全对齐 deploy_mujoco.py:
  obs = [ang_vel(3) | proj_grav(3) | cmd(3) | dof_pos_rel(12) | dof_vel(12) | last_action(12) | sin_phase(1) | cos_phase(1)]

用法:
    python deploy_loc_x2.py
"""

import csv
import os
import time
from threading import Lock, Thread
from dataclasses import dataclass
from enum import Enum, auto
from typing import Dict, List

import numpy as np
import torch
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from aimdk_msgs.msg import JointCommand, JointCommandArray, JointStateArray
from sensor_msgs.msg import Imu


# ── QoS ───────────────────────────────────────────────────────────────────────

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


# ── 关节定义 ───────────────────────────────────────────────────────────────────

# 策略控制的12个腿部关节（顺序必须与训练时一致）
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

# 上肢关节（保持默认角度，不参与推理）
UPPER_JOINT_NAMES = [
    "waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint",
    "left_shoulder_pitch_joint",  "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",    "left_elbow_pitch_joint",
    "left_elbow_roll_joint",      "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",   "right_elbow_pitch_joint",
    "right_elbow_roll_joint",     "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
UPPER_DEFAULT_Q  = np.zeros(len(UPPER_JOINT_NAMES), dtype=np.float32)

# 腰部 3 轴用较高刚度锁定（训练时 waist fixed），手臂用低刚度
_WAIST_KPS = [200.0, 220.0, 200.0]   # waist_yaw, waist_pitch, waist_roll
_WAIST_KDS = [10.0,  10.0,  10.0]
_ARM_KPS   = [25.0] * (len(UPPER_JOINT_NAMES) - 3)
_ARM_KDS   = [2.0]  * (len(UPPER_JOINT_NAMES) - 3)
UPPER_KPS  = np.array(_WAIST_KPS + _ARM_KPS, dtype=np.float32)
UPPER_KDS  = np.array(_WAIST_KDS + _ARM_KDS, dtype=np.float32)


# ── 状态机 ─────────────────────────────────────────────────────────────────────

class State(Enum):
    INIT    = auto()   # 插值到初始位姿
    WAITING = auto()   # 等待用户确认
    RUNNING = auto()   # 策略推理


def quat_rotate_inverse(q, v):
    # q: [w, x, y, z], v: array-like (3,)
    # Returns v rotated into body frame (R^T @ v)
    qw, qx, qy, qz = q
    v = np.array(v, dtype=np.float64)
    # R^T @ v, where R is the rotation matrix from q
    x = (1 - 2*(qy*qy + qz*qz))*v[0] + 2*(qx*qy + qw*qz)*v[1] + 2*(qx*qz - qw*qy)*v[2]
    y = 2*(qx*qy - qw*qz)*v[0] + (1 - 2*(qx*qx + qz*qz))*v[1] + 2*(qy*qz + qw*qx)*v[2]
    z = 2*(qx*qz + qw*qy)*v[0] + 2*(qy*qz - qw*qx)*v[1] + (1 - 2*(qx*qx + qy*qy))*v[2]
    return np.array([x, y, z], dtype=np.float32)


def get_gravity_orientation(quaternion):
    # quaternion: [w, x, y, z] (MuJoCo convention)
    gravity_vec = [0.0, 0.0, -1.0]
    return quat_rotate_inverse(quaternion, gravity_vec)



# ── 控制节点 ───────────────────────────────────────────────────────────────────

class X2LocomotionNode(Node):

    def __init__(self, cfg: dict):
        super().__init__("x2_locomotion_node")
        self.lock = Lock()

        # ── 配置参数 ────────────────────────────────────────────────────────────
        self.num_actions     = cfg["num_actions"]       # 12
        self.num_obs         = cfg["num_obs"]           # 47
        self.default_angles  = np.array(cfg["default_angles"], dtype=np.float32)
        self.kps             = np.array(cfg["kps"],             dtype=np.float32)
        self.kds             = np.array(cfg["kds"],             dtype=np.float32)
        self.ang_vel_scale   = float(cfg.get("ang_vel_scale", 0.25))
        self.dof_pos_scale   = float(cfg.get("dof_pos_scale", 1.0))
        self.dof_vel_scale   = float(cfg.get("dof_vel_scale", 0.05))
        self.action_scale    = float(cfg.get("action_scale",  0.2))
        self.cmd_scale       = np.array(cfg["cmd_scale"], dtype=np.float32)
        self.cmd             = np.array(cfg.get("cmd_init", [0.0, 0.0, 0.0]), dtype=np.float32)
        control_hz           = float(cfg.get("control_hz", 1000.0))
        policy_hz            = float(cfg.get("policy_hz", 50.0))
        self.control_dt      = 1.0 / control_hz
        # 每隔 policy_decimation 个控制步做一次策略推理
        self.policy_decimation = max(1, round(control_hz / policy_hz))

        # ── 运行时缓冲 ──────────────────────────────────────────────────────────
        self.action          = np.zeros(self.num_actions, dtype=np.float32)
        self.obs             = np.zeros(self.num_obs,     dtype=np.float32)
        self.latest_ang_vel  = np.zeros(3, dtype=np.float32)
        self.latest_proj_grav = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        self._joint_pos: Dict[str, float] = {}
        self._joint_vel: Dict[str, float] = {}
        self.step_count      = 0   # 控制步计数
        self.policy_step     = 0   # 推理步计数（用于 phase）

        # ── 前10帧 debug 记录 ───────────────────────────────────────────────────
        self._debug_log_path = os.path.join(os.path.dirname(__file__), "debug_first10frames.txt")
        self._debug_saved    = False

        # ── CSV 记录 ─────────────────────────────────────────────────────────────
        self._csv_path = os.path.join(os.path.dirname(__file__), "obs_action_log.csv")
        self._csv_file = None
        self._csv_writer = None
        self._csv_enabled = False
        self._csv_max_duration_s = float(cfg.get("csv_duration_s", 5.0))
        self._csv_start_policy_step = 0

        # ── 初始化阶段参数 ──────────────────────────────────────────────────────
        init_duration        = float(cfg.get("init_duration", 3.0))   # 插值时长（秒）
        self._init_steps     = int(init_duration * control_hz)
        self._init_step_cnt  = 0
        self._init_start_q   = None   # 插值起点，在第一个 control_step 里从关节状态读取
        self._state          = State.INIT

        # ── TorchScript 策略 ────────────────────────────────────────────────────
        policy_path = cfg["policy_path"]
        self.get_logger().info(f"Loading policy from: {policy_path}")
        self.policy = torch.jit.load(policy_path)
        self.policy.eval()
        self.get_logger().info("Policy loaded.")

        # ── ROS2 Publishers / Subscribers ──────────────────────────────────────
        self.pub_leg   = self.create_publisher(JointCommandArray, '/aima/hal/joint/leg/command',   publisher_qos)
        self.pub_waist = self.create_publisher(JointCommandArray, '/aima/hal/joint/waist/command', publisher_qos)
        self.pub_arm   = self.create_publisher(JointCommandArray, '/aima/hal/joint/arm/command',   publisher_qos)

        self.create_subscription(JointStateArray, '/aima/hal/joint/leg/state',
                                 self._cb_joint_state, subscriber_qos)
        self.create_subscription(JointStateArray, '/aima/hal/joint/waist/state',
                                 self._cb_joint_state, subscriber_qos)
        self.create_subscription(JointStateArray, '/aima/hal/joint/arm/state',
                                 self._cb_joint_state, subscriber_qos)
        self.create_subscription(Imu, '/aima/hal/imu/chest/state',
                                 self._cb_imu, subscriber_qos)

        self.create_timer(self.control_dt, self.control_step)
        self.get_logger().info(
            f"X2 locomotion node started. control={control_hz:.0f} Hz, "
            f"policy={policy_hz:.0f} Hz (decimation={self.policy_decimation})."
        )

    # ── 传感器回调 ─────────────────────────────────────────────────────────────

    def _cb_joint_state(self, msg: JointStateArray):
        with self.lock:
            for j in msg.joints:
                self._joint_pos[j.name] = j.position
                self._joint_vel[j.name] = j.velocity

    def _cb_imu(self, msg: Imu):
        with self.lock:
            self.latest_ang_vel[0] = msg.angular_velocity.x
            self.latest_ang_vel[1] = msg.angular_velocity.y
            self.latest_ang_vel[2] = msg.angular_velocity.z
            # projected gravity = R^T @ [0, 0, -1]，与 deploy_mujoco.py 的 get_gravity_orientation 对齐
            w = msg.orientation.w
            x = msg.orientation.x
            y = msg.orientation.y
            z = msg.orientation.z
            self.latest_proj_grav = get_gravity_orientation([w,x,y,z])

    # ── 主控制循环 ─────────────────────────────────────────────────────────────

    def control_step(self):
        if self._state == State.INIT:
            self._step_init()
        elif self._state == State.WAITING:
            self._hold_init_pose()
        elif self._state == State.RUNNING:
            self._step_running()

    def _step_init(self):
        """缓慢插值到 default_angles，到位后提示用户确认。"""
        with self.lock:
            if self._init_start_q is None:
                # 第一拍：从当前关节状态读取起点
                self._init_start_q = np.array(
                    [self._joint_pos.get(n, self.default_angles[i])
                     for i, n in enumerate(LEG_JOINT_NAMES)],
                    dtype=np.float32,
                )

        self._init_step_cnt += 1
        alpha = min(self._init_step_cnt / self._init_steps, 1.0)
        target = (1.0 - alpha) * self._init_start_q + alpha * self.default_angles

        leg_cmd_array = JointCommandArray()
        for i, name in enumerate(LEG_JOINT_NAMES):
            cmd = JointCommand()
            cmd.name      = name
            cmd.position  = float(target[i])
            cmd.velocity  = 0.0
            cmd.stiffness = float(self.kps[i])
            cmd.damping   = float(self.kds[i])
            cmd.effort    = 0.0
            leg_cmd_array.joints.append(cmd)
        self.pub_leg.publish(leg_cmd_array)
        self._publish_upper_body()

        if alpha >= 1.0:
            self._state = State.WAITING
            self.get_logger().info(
                "\n====================================================\n"
                "  机器人已到达初始位姿，请确认姿态安全。\n"
                "  确认后在终端按 [Enter] 开始策略推理...\n"
                "===================================================="
            )
            Thread(target=self._wait_for_confirm, daemon=True).start()

    def _hold_init_pose(self):
        """WAITING 阶段：持续发送 default_angles，保持初始位姿。"""
        leg_cmd_array = JointCommandArray()
        for i, name in enumerate(LEG_JOINT_NAMES):
            cmd = JointCommand()
            cmd.name      = name
            cmd.position  = float(self.default_angles[i])
            cmd.velocity  = 0.0
            cmd.stiffness = float(self.kps[i])
            cmd.damping   = float(self.kds[i])
            cmd.effort    = 0.0
            leg_cmd_array.joints.append(cmd)
        self.pub_leg.publish(leg_cmd_array)
        self._publish_upper_body()

    def _wait_for_confirm(self):
        """阻塞等待用户按 Enter，然后切换到 RUNNING 状态。"""
        try:
            input()
        except EOFError:
            pass
        self._state = State.RUNNING
        self.step_count = 0
        self.policy_step = 0
        self.action[:] = 0.0
        self._debug_saved = False
        open(self._debug_log_path, "w").close()  # 清空旧记录

        # 初始化 CSV 文件（每次启动推理都重新创建）
        if self._csv_file is not None:
            self._csv_file.close()
        self._csv_file = open(self._csv_path, "w", newline="")
        obs_headers    = [f"obs_{i}"    for i in range(self.num_obs)]
        action_headers = [f"action_{i}" for i in range(self.num_actions)]
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow(["policy_step"] + obs_headers + action_headers)
        self._csv_enabled = True
        self._csv_start_policy_step = self.policy_step
        self.get_logger().info(f"CSV 记录已开启(固定采集{self._csv_max_duration_s:.1f}s): {self._csv_path}")

        self.get_logger().info("确认收到，开始策略推理。")

    def _step_running(self):
        self.step_count += 1

        with self.lock:
            # 读取腿部关节状态
            qj  = np.array([self._joint_pos.get(n, self.default_angles[i])
                             for i, n in enumerate(LEG_JOINT_NAMES)], dtype=np.float32)
            dqj = np.array([self._joint_vel.get(n, 0.0)
                             for n in LEG_JOINT_NAMES], dtype=np.float32)
            ang_vel   = self.latest_ang_vel.copy()
            proj_grav = self.latest_proj_grav.copy()

        # ── 策略推理（每 policy_decimation 个控制步执行一次）────────────────────
        if self.step_count % self.policy_decimation == 1 or self.policy_decimation == 1:
            self.policy_step += 1

            # ── 构造观测（与 deploy_mujoco.py 完全对齐）────────────────────────
            qj_obs  = (qj - self.default_angles) * self.dof_pos_scale
            dqj_obs = dqj * self.dof_vel_scale
            omega   = ang_vel * self.ang_vel_scale

            period    = 0.8
            count     = self.policy_step * self.control_dt * self.policy_decimation
            phase     = count % period / period
            sin_phase = np.sin(2 * np.pi * phase)
            cos_phase = np.cos(2 * np.pi * phase)

            N = self.num_actions
            self.obs[:3]                   = omega
            self.obs[3:6]                  = proj_grav
            self.obs[6:9]                  = self.cmd * self.cmd_scale
            self.obs[9      : 9 + N]       = qj_obs
            self.obs[9 + N  : 9 + 2*N]    = dqj_obs
            self.obs[9 + 2*N: 9 + 3*N]    = self.action
            self.obs[9 + 3*N]              = sin_phase
            self.obs[9 + 3*N + 1]          = cos_phase

            obs_tensor = torch.from_numpy(self.obs).unsqueeze(0)
            with torch.no_grad():
                self.action = self.policy(obs_tensor).detach().numpy().squeeze()

        # ── 目标位置 → 发布腿部指令（每控制步都发，复用上一次 action）──────────
        target_dof_pos = self.default_angles + self.action * self.action_scale

        # ── 写入 CSV ─────────────────────────────────────────────────────
        if self._csv_writer is not None and self._csv_enabled:
            policy_dt = self.control_dt * self.policy_decimation
            elapsed_s = (self.policy_step - self._csv_start_policy_step) * policy_dt
            if elapsed_s <= self._csv_max_duration_s:
                self._csv_writer.writerow(
                    [self.policy_step] + self.obs.tolist() + target_dof_pos.tolist()
                )
                self._csv_file.flush()
            else:
                self._csv_enabled = False
                self._csv_file.close()
                self.get_logger().info(f"CSV 记录已结束(已采集{self._csv_max_duration_s:.1f}s): {self._csv_path}")

        leg_cmd_array = JointCommandArray()
        for i, name in enumerate(LEG_JOINT_NAMES):
            cmd = JointCommand()
            cmd.name     = name
            cmd.position = float(target_dof_pos[i])
            cmd.velocity = 0.0
            cmd.stiffness = float(self.kps[i])
            cmd.damping   = float(self.kds[i])
            cmd.effort    = 0.0
            leg_cmd_array.joints.append(cmd)
        self.pub_leg.publish(leg_cmd_array)

        # ── 上肢保持默认位置 ─────────────────────────────────────────────────────
        self._publish_upper_body()

    def _publish_upper_body(self):
        waist_cmds = JointCommandArray()
        arm_cmds   = JointCommandArray()
        for i, name in enumerate(UPPER_JOINT_NAMES):
            cmd = JointCommand()
            cmd.name     = name
            cmd.position = float(UPPER_DEFAULT_Q[i])
            cmd.velocity = 0.0
            cmd.stiffness = float(UPPER_KPS[i])
            cmd.damping   = float(UPPER_KDS[i])
            cmd.effort   = 0.0
            if "waist" in name:
                waist_cmds.joints.append(cmd)
            else:
                arm_cmds.joints.append(cmd)
        self.pub_waist.publish(waist_cmds)
        self.pub_arm.publish(arm_cmds)


# ── 主入口 ─────────────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)

    config_path = os.path.join(os.path.dirname(__file__), 'configs', 'x2_legs_only.yaml')
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    node = X2LocomotionNode(cfg)

    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        if node._csv_file is not None:
            node._csv_file.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

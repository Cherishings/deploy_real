#!/usr/bin/env python3
"""
X2 Legs-Only 行走策略 真机部署脚本 —— sim2sim.py 对齐版

推理逻辑完全对齐 humanoid-gym/scripts/sim2sim.py:
  obs = [sin_phase(1) | cos_phase(1) | cmd(3) | dof_pos_abs(12) | dof_vel(12) | last_action(12) | ang_vel_raw(3) | euler(3)]
  相位周期: 0.64 s
  关节角: 绝对值（不减 default_angles）
  omega:  raw（无缩放）
  姿态:   欧拉角 [roll, pitch, yaw]

配置文件: configs/x2_legs_only_sim2sim.yaml

用法:
    python deploy_loc_x2_sim2sim.py
"""

import csv
import math
import os
import time
from collections import deque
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

# 腰部 3 轴用较高刚度锁定（训练时 waist fixed），手臂刚度同样拉满
_WAIST_KPS = [200.0, 200.0, 200.0]   # waist_yaw, waist_pitch, waist_roll
_WAIST_KDS = [10.0,  10.0,  10.0]
_ARM_KPS   = [200.0] * (len(UPPER_JOINT_NAMES) - 3)
_ARM_KDS   = [10.0]  * (len(UPPER_JOINT_NAMES) - 3)
UPPER_KPS  = np.array(_WAIST_KPS + _ARM_KPS, dtype=np.float32)
UPPER_KDS  = np.array(_WAIST_KDS + _ARM_KDS, dtype=np.float32)


# ── 状态机 ─────────────────────────────────────────────────────────────────────

class State(Enum):
    INIT    = auto()   # 插值到初始位姿
    WAITING = auto()   # 等待用户确认
    RUNNING = auto()   # 策略推理


def quaternion_to_euler_array(quat):
    """Convert quaternion [x, y, z, w] to euler angles [roll, pitch, yaw].

    Matches sim2sim.py convention exactly. Angles > pi are wrapped.
    """
    x, y, z, w = quat
    # Roll (x-axis)
    t0 = +2.0 * (w * x + y * z)
    t1 = +1.0 - 2.0 * (x * x + y * y)
    roll_x = math.atan2(t0, t1)
    # Pitch (y-axis)
    t2 = +2.0 * (w * y - z * x)
    t2 = max(-1.0, min(1.0, t2))
    pitch_y = math.asin(t2)
    # Yaw (z-axis)
    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw_z = math.atan2(t3, t4)
    return np.array([roll_x, pitch_y, yaw_z], dtype=np.float32)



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
        self.clip_observations = float(cfg.get("clip_observations", 18.0))
        self.frame_stack     = int(cfg.get("frame_stack", 1))
        self.action          = np.zeros(self.num_actions, dtype=np.float32)
        self.obs             = np.zeros(self.num_obs,     dtype=np.float32)
        # Rolling history for frame stacking (oldest → newest)
        self.obs_history     = deque(
            [np.zeros(self.num_obs, dtype=np.float32) for _ in range(self.frame_stack)],
            maxlen=self.frame_stack,
        )
        self.latest_ang_vel  = np.zeros(3, dtype=np.float32)
        # IMU 欧拉角 [roll, pitch, yaw]，对齐 sim2sim.py 的 eu_ang
        self.latest_euler    = np.zeros(3, dtype=np.float32)
        self._joint_pos: Dict[str, float] = {}
        self._joint_vel: Dict[str, float] = {}
        self.step_count      = 0   # 控制步计数（=已过真实时间 / control_dt）
        self.policy_step     = 0   # 推理步计数

        # ── 前10帧 debug 记录 ───────────────────────────────────────────────────
        self._debug_log_path = os.path.join(os.path.dirname(__file__), "debug_first10frames.txt")
        self._debug_saved    = False

        # ── CSV 记录 ─────────────────────────────────────────────────────────────
        self._csv_path = os.path.join(os.path.dirname(__file__), "obs_action_log.csv")
        self._csv_file = None
        self._csv_writer = None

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
            # 欧拉角（对齐 sim2sim.py quaternion_to_euler_array），输入格式 [x,y,z,w]
            quat_xyzw = [msg.orientation.x, msg.orientation.y,
                         msg.orientation.z, msg.orientation.w]
            eu = quaternion_to_euler_array(quat_xyzw)
            # 与 sim2sim.py 保持一致：将超出 (-pi, pi] 的角度折回
            eu[eu > math.pi] -= 2 * math.pi
            self.latest_euler = eu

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
        for i in range(self.frame_stack):
            self.obs_history[i][:] = 0.0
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
        self.get_logger().info(f"CSV 记录已开启: {self._csv_path}")

        self.get_logger().info("确认收到，开始策略推理。")

    def _step_running(self):
        self.step_count += 1

        with self.lock:
            # 读取腿部关节状态
            qj  = np.array([self._joint_pos.get(n, self.default_angles[i])
                             for i, n in enumerate(LEG_JOINT_NAMES)], dtype=np.float32)
            dqj = np.array([self._joint_vel.get(n, 0.0)
                             for n in LEG_JOINT_NAMES], dtype=np.float32)
            ang_vel = self.latest_ang_vel.copy()   # raw，不缩放（对齐 sim2sim.py）
            euler   = self.latest_euler.copy()     # [roll, pitch, yaw]

        # ── 策略推理（每 policy_decimation 个控制步执行一次）────────────────────
        if self.step_count % self.policy_decimation == 1 or self.policy_decimation == 1:
            self.policy_step += 1

            # ── 相位（对齐 sim2sim.py: count_lowlevel * dt，周期 0.64 s）──────
            # step_count * control_dt = 到目前为止的真实经过时间
            period    = 0.64
            t         = self.step_count * self.control_dt
            sin_phase = math.sin(2 * math.pi * t / period)
            cos_phase = math.cos(2 * math.pi * t / period)

            # ── 构造观测（完全对齐 sim2sim.py obs 布局）────────────────────────
            # [0]      sin_phase
            # [1]      cos_phase
            # [2:5]    cmd × cmd_scale  (vx*lin_vel, vy*lin_vel, dyaw*ang_vel)
            # [5:17]   q_absolute × dof_pos_scale   （绝对关节角，不减默认值）
            # [17:29]  dq × dof_vel_scale
            # [29:41]  last_action
            # [41:44]  angular_velocity（raw，无缩放）
            # [44:47]  euler [roll, pitch, yaw]
            N = self.num_actions
            self.obs[0]       = sin_phase
            self.obs[1]       = cos_phase
            self.obs[2:5]     = self.cmd * self.cmd_scale
            self.obs[5:5+N]   = qj * self.dof_pos_scale          # 绝对关节角
            self.obs[5+N:5+2*N]   = dqj * self.dof_vel_scale
            self.obs[5+2*N:5+3*N] = self.action
            self.obs[5+3*N:5+3*N+3] = ang_vel                    # raw omega
            self.obs[5+3*N+3:5+3*N+6] = euler                    # roll, pitch, yaw

            # obs clipping（对齐 sim2sim.py clip_observations）
            self.obs = np.clip(self.obs, -self.clip_observations, self.clip_observations)

            # 更新帧历史（最新帧追加到右端）
            self.obs_history.append(self.obs.copy())

            # 拼接所有历史帧：shape (1, frame_stack × num_obs)
            policy_input = np.concatenate(list(self.obs_history), axis=0)
            obs_tensor = torch.from_numpy(policy_input).unsqueeze(0)
            with torch.no_grad():
                self.action = self.policy(obs_tensor).detach().numpy().squeeze()

        # ── 目标位置 → 发布腿部指令（每控制步都发，复用上一次 action）──────────
        target_dof_pos = self.default_angles + self.action * self.action_scale

        # ── 写入 CSV ─────────────────────────────────────────────────────
        if self._csv_writer is not None:
            self._csv_writer.writerow(
                [self.policy_step] + self.obs.tolist() + target_dof_pos.tolist()
            )
            self._csv_file.flush()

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

    config_path = os.path.join(os.path.dirname(__file__), 'configs', 'x2_legs_only_sim2sim.yaml')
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
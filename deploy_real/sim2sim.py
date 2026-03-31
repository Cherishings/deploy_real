# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2024 Beijing RobotEra TECHNOLOGY CO.,LTD. All rights reserved.


import math
import numpy as np
import mujoco, mujoco_viewer
from tqdm import tqdm
from collections import deque
from scipy.spatial.transform import Rotation as R
from humanoid import LEGGED_GYM_ROOT_DIR
from humanoid.envs import X2LegsOnlyRoughCfg
from humanoid.envs.x2_legs_only.x2_legs_only_env import X2_JOINT_ORDER
import torch


class cmd:
    vx = 0.4
    vy = 0.0
    dyaw = 0.0


def add_uniform_noise(arr, scale):
    if scale <= 0:
        return arr
    return arr + np.random.uniform(-scale, scale, size=arr.shape)


def quaternion_to_euler_array(quat):
    # Ensure quaternion is in the correct format [x, y, z, w]
    x, y, z, w = quat
    
    # Roll (x-axis rotation)
    t0 = +2.0 * (w * x + y * z)
    t1 = +1.0 - 2.0 * (x * x + y * y)
    roll_x = np.arctan2(t0, t1)
    
    # Pitch (y-axis rotation)
    t2 = +2.0 * (w * y - z * x)
    t2 = np.clip(t2, -1.0, 1.0)
    pitch_y = np.arcsin(t2)
    
    # Yaw (z-axis rotation)
    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw_z = np.arctan2(t3, t4)
    
    # Returns roll, pitch, yaw in a NumPy array in radians
    return np.array([roll_x, pitch_y, yaw_z])

def get_obs(data):
    '''Extracts an observation from the mujoco data structure
    '''
    q = data.qpos.astype(np.double)
    dq = data.qvel.astype(np.double)
    quat = data.sensor('body-orientation').data[[1, 2, 3, 0]].astype(np.double)
    r = R.from_quat(quat)
    v = r.apply(data.qvel[:3], inverse=True).astype(np.double)  # In the base frame
    omega = data.sensor('body-angular-velocity').data.astype(np.double)
    gvec = r.apply(np.array([0., 0., -1.]), inverse=True).astype(np.double)
    return (q, dq, quat, v, omega, gvec)


def get_joint_indices(model, joint_names):
    qpos_idx = []
    qvel_idx = []
    for name in joint_names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id == -1:
            raise ValueError(f"Joint {name} not found in MuJoCo model")
        qpos_idx.append(model.jnt_qposadr[joint_id])
        qvel_idx.append(model.jnt_dofadr[joint_id])
    return np.array(qpos_idx, dtype=np.int32), np.array(qvel_idx, dtype=np.int32)

def pd_control(target_q, q, kp, target_dq, dq, kd):
    '''Calculates torques from position commands
    '''
    return (target_q - q) * kp + (target_dq - dq) * kd

def run_mujoco(policy, cfg):
    """
    Run the Mujoco simulation using the provided policy and configuration.

    Args:
        policy: The policy used for controlling the simulation.
        cfg: The configuration object containing simulation settings.

    Returns:
        None
    """
    model = mujoco.MjModel.from_xml_path(cfg.sim_config.mujoco_model_path)
    model.opt.timestep = cfg.sim_config.dt
    data = mujoco.MjData(model)
    qpos_idx, qvel_idx = get_joint_indices(model, X2_JOINT_ORDER)
    default_dof_pos = np.array(
        [cfg.init_state.default_joint_angles[name] for name in X2_JOINT_ORDER],
        dtype=np.double,
    )
    mujoco.mj_step(model, data)
    viewer = mujoco_viewer.MujocoViewer(model, data)

    target_q = np.zeros((cfg.env.num_actions), dtype=np.double)
    action = np.zeros((cfg.env.num_actions), dtype=np.double)

    hist_obs = deque()
    for _ in range(cfg.env.frame_stack):
        hist_obs.append(np.zeros([1, cfg.env.num_single_obs], dtype=np.double))

    count_lowlevel = 0
    obs_noise = cfg.sim_config.obs_noise


    for _ in tqdm(range(int(cfg.sim_config.sim_duration / cfg.sim_config.dt)), desc="Simulating..."):

        # Obtain an observation
        q_all, dq_all, quat, v, omega, gvec = get_obs(data)
        q = q_all[qpos_idx]
        dq = dq_all[qvel_idx]

        # 1000hz -> 100hz
        if count_lowlevel % cfg.sim_config.decimation == 0:

            obs = np.zeros([1, cfg.env.num_single_obs], dtype=np.float32)
            eu_ang = quaternion_to_euler_array(quat)
            eu_ang[eu_ang > math.pi] -= 2 * math.pi
            q_centered = q - default_dof_pos
            dq_scaled = dq * cfg.normalization.obs_scales.dof_vel
            omega_scaled = omega * cfg.normalization.obs_scales.ang_vel
            eu_ang_scaled = eu_ang * cfg.normalization.obs_scales.quat

            sin_phase = math.sin(2 * math.pi * count_lowlevel * cfg.sim_config.dt  / 0.64)
            cos_phase = math.cos(2 * math.pi * count_lowlevel * cfg.sim_config.dt  / 0.64)

            q_noisy = add_uniform_noise(q_centered, obs_noise["dof_pos"]) * cfg.normalization.obs_scales.dof_pos
            dq_noisy = add_uniform_noise(dq_scaled, obs_noise["dof_vel"])
            action_noisy = add_uniform_noise(action, obs_noise["actions"])
            omega_noisy = add_uniform_noise(omega_scaled, obs_noise["ang_vel"])
            euler_noisy = add_uniform_noise(eu_ang_scaled, obs_noise["euler"])
            cmd_x = add_uniform_noise(np.array([cmd.vx * cfg.normalization.obs_scales.lin_vel], dtype=np.float32), obs_noise["cmd_lin_vel"])[0]
            cmd_y = add_uniform_noise(np.array([cmd.vy * cfg.normalization.obs_scales.lin_vel], dtype=np.float32), obs_noise["cmd_lin_vel"])[0]
            cmd_yaw = add_uniform_noise(np.array([cmd.dyaw * cfg.normalization.obs_scales.ang_vel], dtype=np.float32), obs_noise["cmd_ang_vel"])[0]
            sin_phase = add_uniform_noise(np.array([sin_phase], dtype=np.float32), obs_noise["phase"])[0]
            cos_phase = add_uniform_noise(np.array([cos_phase], dtype=np.float32), obs_noise["phase"])[0]

            obs[0, 0] = sin_phase
            obs[0, 1] = cos_phase
            obs[0, 2] = cmd_x
            obs[0, 3] = cmd_y
            obs[0, 4] = cmd_yaw
            obs[0, 5:17] = q_noisy
            obs[0, 17:29] = dq_noisy
            obs[0, 29:41] = action_noisy
            obs[0, 41:44] = omega_noisy
            obs[0, 44:47] = euler_noisy

            obs = np.clip(obs, -cfg.normalization.clip_observations, cfg.normalization.clip_observations)

            hist_obs.append(obs)
            hist_obs.popleft()

            policy_input = np.zeros([1, cfg.env.num_observations], dtype=np.float32)
            for i in range(cfg.env.frame_stack):
                policy_input[0, i * cfg.env.num_single_obs : (i + 1) * cfg.env.num_single_obs] = hist_obs[i][0, :]
            action[:] = policy(torch.tensor(policy_input))[0].detach().numpy()
            action = np.clip(action, -cfg.normalization.clip_actions, cfg.normalization.clip_actions)

            target_q = action * cfg.control.action_scale + default_dof_pos


        target_dq = np.zeros((cfg.env.num_actions), dtype=np.double)
        # Generate PD control
        tau = pd_control(target_q, q, cfg.robot_config.kps,
                        target_dq, dq, cfg.robot_config.kds)  # Calc torques
        tau = np.clip(tau, -cfg.robot_config.tau_limit, cfg.robot_config.tau_limit)  # Clamp torques
        data.ctrl = tau

        mujoco.mj_step(model, data)
        if count_lowlevel % cfg.sim_config.render_decimation == 0:
            viewer.render()
        count_lowlevel += 1

    viewer.close()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Deployment script.')
    parser.add_argument('--load_model', type=str, required=True,
                        help='Run to load from.')
    parser.add_argument('--terrain', action='store_true', help='terrain or plane')
    parser.add_argument('--sim_duration', type=float, default=60.0,
                        help='Simulation duration in seconds.')
    parser.add_argument('--render_decimation', type=int, default=4,
                        help='Render once every N low-level simulation steps.')
    args = parser.parse_args()

    class Sim2simCfg(X2LegsOnlyRoughCfg):

        class sim_config:
            if args.terrain:
                mujoco_model_path = f'{LEGGED_GYM_ROOT_DIR}/resources/robots/XBot/mjcf/XBot-L-terrain.xml'
            else:
                mujoco_model_path = f'/home/songhat/code_workspace/pnd/pnd_rl_gym/resources/robots/X2_URDF-v1.3.0/scene_legs_only.xml'
            sim_duration = args.sim_duration
            dt = 0.001
            decimation = 10
            render_decimation = max(1, args.render_decimation)
            obs_noise = {
                "phase": 0.0,
                "cmd_lin_vel": 0.0,
                "cmd_ang_vel": 0.0,
                "dof_pos": 0.0,
                "dof_vel": 0.0,
                "actions": 0.0,
                "ang_vel": 0.4,
                "euler": 0.0,
            }

        class robot_config:
            kps = np.array([120, 120, 120, 150, 40, 30, 120, 120, 120, 150, 40, 30], dtype=np.double)
            kds = np.array([5, 5, 5, 5, 3, 2, 5, 5, 5, 5, 3, 2], dtype=np.double)
            tau_limit = 200. * np.ones(12, dtype=np.double)

    policy = torch.jit.load(args.load_model)
    run_mujoco(policy, Sim2simCfg())

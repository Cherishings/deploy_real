#!/usr/bin/env python3
"""
绘制 obs_action_log.csv 的时序图（每组单独一张图）

用法:
    python plot_obs_action.py [csv_path]

若不指定 csv_path，默认使用脚本同目录下的 obs_action_log.csv。
每张图保存为 plot_<group_name>.png（与 csv 同目录）。
"""

import os
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── 路径 ───────────────────────────────────────────────────────────────────────

if len(sys.argv) > 1:
    csv_path = sys.argv[1]
else:
    csv_path = os.path.join(os.path.dirname(__file__), 'obs_action_log.csv')

out_dir = os.path.join(os.path.dirname(csv_path), 'plots')
os.makedirs(out_dir, exist_ok=True)

# ── 读取数据 ───────────────────────────────────────────────────────────────────

df = pd.read_csv(csv_path)
steps = df['policy_step'].values

obs_cols    = [c for c in df.columns if c.startswith('obs_')]
action_cols = [c for c in df.columns if c.startswith('action_')]

# ── 可读标签 ───────────────────────────────────────────────────────────────────

LEG_JOINT_NAMES = [
    "L_hip_pitch", "L_hip_roll", "L_hip_yaw", "L_knee",
    "L_ank_pitch", "L_ank_roll",
    "R_hip_pitch", "R_hip_roll", "R_hip_yaw", "R_knee",
    "R_ank_pitch", "R_ank_roll",
]

groups = {
    'ang_vel':       (obs_cols[0:3],   ['wx', 'wy', 'wz']),
    'proj_grav':     (obs_cols[3:6],   ['gx', 'gy', 'gz']),
    'cmd':           (obs_cols[6:9],   ['vx', 'vy', 'yaw']),
    'dof_pos_rel':   (obs_cols[9:21],  LEG_JOINT_NAMES),
    'dof_vel':       (obs_cols[21:33], LEG_JOINT_NAMES),
    'last_action':   (obs_cols[33:45], LEG_JOINT_NAMES),
    'sin_cos_phase': (obs_cols[45:47], ['sin_φ', 'cos_φ']),
    'action':        (action_cols,     LEG_JOINT_NAMES),
}

# ── 每组单独绘图 ───────────────────────────────────────────────────────────────

for name, (cols, labels) in groups.items():
    fig, ax = plt.subplots(figsize=(14, 5))
    for col, label in zip(cols, labels):
        ax.plot(steps, df[col].values, linewidth=1.0, label=label)
    ax.set_title(name, fontsize=13)
    ax.set_xlabel('policy_step')
    ax.set_ylabel(name)
    ax.legend(fontsize=8, ncol=min(len(cols), 6), loc='upper right')
    ax.grid(True, linewidth=0.4)
    plt.tight_layout()
    out_path = os.path.join(out_dir, f'plot_{name}.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"saved: {out_path}")
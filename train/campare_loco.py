#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import pickle as pkl

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# Model definition (must match training)
# ============================================================

class Act(nn.Module):
    def __init__(self, act, slope=0.05):
        super().__init__()
        self.act = act
        self.slope = slope
        self.shift = torch.log(torch.tensor(2.0)).item()

    def forward(self, x):
        if self.act == "relu":
            return F.relu(x)
        elif self.act == "leaky_relu":
            return F.leaky_relu(x)
        elif self.act == "sp":
            return F.softplus(x, beta=1.0)
        elif self.act == "leaky_sp":
            return F.softplus(x, beta=1.0) - self.slope * F.relu(-x)
        elif self.act == "elu":
            return F.elu(x, alpha=1.0)
        elif self.act == "leaky_elu":
            return F.elu(x, alpha=1.0) - self.slope * F.relu(-x)
        elif self.act == "ssp":
            return F.softplus(x, beta=1.0) - self.shift
        elif self.act == "leaky_ssp":
            return F.softplus(x, beta=1.0) - self.slope * F.relu(-x) - self.shift
        elif self.act == "tanh":
            return torch.tanh(x)
        elif self.act == "leaky_tanh":
            return torch.tanh(x) + self.slope * x
        elif self.act == "swish":
            return torch.sigmoid(x) * x
        elif self.act == "softsign":
            return F.softsign(x)
        else:
            raise RuntimeError(f"Undefined activation: {self.act}")


class ActuatorNet(nn.Module):
    def __init__(self, in_dim, units=100, layers=4, out_dim=1, act="softsign"):
        super().__init__()
        mods = [nn.Linear(in_dim, units), Act(act)]
        for _ in range(layers - 1):
            mods += [nn.Linear(units, units), Act(act)]
        mods += [nn.Linear(units, out_dim)]
        self.model = nn.Sequential(*mods)

    def forward(self, x):
        return self.model(x)


# ============================================================
# Utils
# ============================================================

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def add_pd_column(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    error = df["desired_delta_from_init"] - df["actual_delta_from_init"]
    df["tau_pd"] = df["stiffness"] * error - df["damping"] * df["actual_velocity"]
    return df


def build_model(model_path: str, in_dim: int, device: str):
    model = ActuatorNet(
        in_dim=in_dim,
        units=100,
        layers=4,
        out_dim=1,
        act="softsign",
    )
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


def predict_nn(df: pd.DataFrame, scaler_info: dict, model, device: str) -> pd.DataFrame:
    df = df.copy()

    input_columns = scaler_info["input_columns"]
    X = df[input_columns].to_numpy(dtype=np.float32)

    if scaler_info.get("use_scale", False):
        scaler = scaler_info["scaler"]
        X = scaler.transform(X).astype(np.float32)

    with torch.no_grad():
        x_tensor = torch.tensor(X, dtype=torch.float32, device=device)
        pred = model(x_tensor).cpu().numpy().reshape(-1)

    df["tau_nn"] = pred
    return df


def compute_metrics(y_true, y_pred):
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


def plot_single_joint(df_joint: pd.DataFrame, outdir: str):
    joint_name = str(df_joint["joint_name"].iloc[0])

    df_joint = df_joint.sort_values("timestamp").copy()
    t0 = df_joint["timestamp"].iloc[0]
    df_joint["t"] = df_joint["timestamp"] - t0

    y_act = df_joint["actual_effort"].to_numpy()
    y_pd = df_joint["tau_pd"].to_numpy()
    y_nn = df_joint["tau_nn"].to_numpy()

    pd_metrics = compute_metrics(y_act, y_pd)
    nn_metrics = compute_metrics(y_act, y_nn)

    fig = plt.figure(figsize=(13, 9))

    ax1 = fig.add_subplot(2, 1, 1)
    ax1.plot(df_joint["t"], y_act, label="ACT (actual effort)")
    ax1.plot(
        df_joint["t"],
        y_pd,
        label=f"PD  | RMSE={pd_metrics['rmse']:.4f}, MAE={pd_metrics['mae']:.4f}, R2={pd_metrics['r2']:.4f}",
    )
    ax1.plot(
        df_joint["t"],
        y_nn,
        label=f"NN  | RMSE={nn_metrics['rmse']:.4f}, MAE={nn_metrics['mae']:.4f}, R2={nn_metrics['r2']:.4f}",
    )
    ax1.set_title(f"{joint_name} : Locomotion-like Torque Comparison")
    ax1.set_ylabel("Torque / Effort")
    ax1.grid(True)
    ax1.legend()

    ax2 = fig.add_subplot(2, 1, 2)
    ax2.plot(df_joint["t"], y_pd - y_act, label="PD - ACT")
    ax2.plot(df_joint["t"], y_nn - y_act, label="NN - ACT")
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Error")
    ax2.grid(True)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{joint_name}_locomotion_like_pd_nn_act.png"), dpi=150)
    plt.close(fig)

    return {
        "joint_name": joint_name,
        "pd_rmse": pd_metrics["rmse"],
        "pd_mae": pd_metrics["mae"],
        "pd_r2": pd_metrics["r2"],
        "nn_rmse": nn_metrics["rmse"],
        "nn_mae": nn_metrics["mae"],
        "nn_r2": nn_metrics["r2"],
    }


def plot_global_overlay(df: pd.DataFrame, outdir: str):
    y_act = df["actual_effort"].to_numpy()
    y_pd = df["tau_pd"].to_numpy()
    y_nn = df["tau_nn"].to_numpy()

    pd_metrics = compute_metrics(y_act, y_pd)
    nn_metrics = compute_metrics(y_act, y_nn)

    df_show = df.sort_values("timestamp").copy()
    n_show = min(len(df_show), 8000)
    df_show = df_show.iloc[:n_show].copy()
    t0 = df_show["timestamp"].iloc[0]
    df_show["t"] = df_show["timestamp"] - t0

    fig = plt.figure(figsize=(13, 9))

    ax1 = fig.add_subplot(2, 1, 1)
    ax1.plot(df_show["t"], df_show["actual_effort"], label="ACT (actual effort)")
    ax1.plot(
        df_show["t"],
        df_show["tau_pd"],
        label=f"PD  | RMSE={pd_metrics['rmse']:.4f}, MAE={pd_metrics['mae']:.4f}, R2={pd_metrics['r2']:.4f}",
    )
    ax1.plot(
        df_show["t"],
        df_show["tau_nn"],
        label=f"NN  | RMSE={nn_metrics['rmse']:.4f}, MAE={nn_metrics['mae']:.4f}, R2={nn_metrics['r2']:.4f}",
    )
    ax1.set_title("Global Locomotion-like Torque Comparison (first chunk)")
    ax1.set_ylabel("Torque / Effort")
    ax1.grid(True)
    ax1.legend()

    ax2 = fig.add_subplot(2, 1, 2)
    ax2.plot(df_show["t"], df_show["tau_pd"] - df_show["actual_effort"], label="PD - ACT")
    ax2.plot(df_show["t"], df_show["tau_nn"] - df_show["actual_effort"], label="NN - ACT")
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Error")
    ax2.grid(True)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "global_locomotion_like_pd_nn_act.png"), dpi=150)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        type=str,
        default="/home/songhat/Downloads/X2_URDF-v1.3.0/X2_URDF-v1.3.0/policy_actuator_data.csv",
        help="path to actuator csv",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="/home/songhat/Downloads/X2_URDF-v1.3.0/X2_URDF-v1.3.0/app/resources/actuator.pt",
        help="path to trained actuator model",
    )
    parser.add_argument(
        "--scaler-path",
        type=str,
        default="/home/songhat/Downloads/X2_URDF-v1.3.0/X2_URDF-v1.3.0/app/resources/scaler.pkl",
        help="path to scaler.pkl used for training this model",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="/home/songhat/Downloads/X2_URDF-v1.3.0/X2_URDF-v1.3.0/evaluation",
        help="directory to save figures",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="cpu or cuda:0",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if "cuda" in args.device and not torch.cuda.is_available():
        print(f"[WARN] {args.device} not available, fallback to cpu")
        args.device = "cpu"

    os.makedirs(args.outdir, exist_ok=True)

    csv_path = args.csv
    scaler_path = args.scaler_path
    model_path = args.model_path

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler not found: {scaler_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    df = pd.read_csv(csv_path)

    required_cols = [
        "timestamp",
        "joint_name",
        "joint_index",
        "actual_delta_from_init",
        "actual_velocity",
        "desired_delta_from_init",
        "stiffness",
        "damping",
        "actual_effort",
    ]
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"Missing required column: {c}")

    df = df.replace([np.inf, -np.inf], np.nan).dropna().copy()

    with open(scaler_path, "rb") as f:
        scaler_info = pkl.load(f)

    input_columns = scaler_info["input_columns"]
    for c in input_columns:
        if c not in df.columns:
            raise ValueError(f"Input column required by scaler/model not found in CSV: {c}")

    model = build_model(
        model_path=model_path,
        in_dim=len(input_columns),
        device=args.device,
    )

    df = add_pd_column(df)
    df = predict_nn(df, scaler_info, model, args.device)

    global_pd = compute_metrics(df["actual_effort"].to_numpy(), df["tau_pd"].to_numpy())
    global_nn = compute_metrics(df["actual_effort"].to_numpy(), df["tau_nn"].to_numpy())

    print("========== Global Locomotion-like Metrics ==========")
    print(
        f"PD | RMSE={global_pd['rmse']:.6f}, "
        f"MAE={global_pd['mae']:.6f}, "
        f"R2={global_pd['r2']:.6f}"
    )
    print(
        f"NN | RMSE={global_nn['rmse']:.6f}, "
        f"MAE={global_nn['mae']:.6f}, "
        f"R2={global_nn['r2']:.6f}"
    )

    plot_global_overlay(df, args.outdir)

    rows = []
    for joint_name in sorted(df["joint_name"].dropna().unique()):
        df_joint = df[df["joint_name"] == joint_name].copy()
        if len(df_joint) == 0:
            continue
        row = plot_single_joint(df_joint, args.outdir)
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    summary_path = os.path.join(args.outdir, "per_joint_metrics_locomotion_like.csv")
    summary_df.to_csv(summary_path, index=False)

    print(f"Saved per-joint metrics to: {summary_path}")
    print(f"Saved plots to: {args.outdir}")


if __name__ == "__main__":
    main()
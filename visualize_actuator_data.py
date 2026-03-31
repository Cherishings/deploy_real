#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os

import pandas as pd
import matplotlib.pyplot as plt


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df["desired_position"] = pd.to_numeric(df["desired_position"], errors="coerce")
    df["actual_position"] = pd.to_numeric(df["actual_position"], errors="coerce")
    df["actual_velocity"] = pd.to_numeric(df["actual_velocity"], errors="coerce")
    df["actual_effort"] = pd.to_numeric(df["actual_effort"], errors="coerce")
    df["error"] = df["desired_position"] - df["actual_position"]
    return df


def plot_single_joint(df: pd.DataFrame, joint_name: str, outdir: str):
    joint_df = df[df["joint_name"] == joint_name].copy()
    if joint_df.empty:
        print(f"[WARN] No data for joint: {joint_name}")
        return

    joint_df = joint_df.sort_values("timestamp")
    t0 = joint_df["timestamp"].iloc[0]
    joint_df["t"] = joint_df["timestamp"] - t0

    fig = plt.figure(figsize=(12, 10))

    ax1 = fig.add_subplot(4, 1, 1)
    ax1.plot(joint_df["t"], joint_df["desired_position"], label="desired_position")
    ax1.plot(joint_df["t"], joint_df["actual_position"], label="actual_position")
    ax1.set_ylabel("Position [rad]")
    ax1.set_title(joint_name)
    ax1.legend()
    ax1.grid(True)

    ax2 = fig.add_subplot(4, 1, 2)
    ax2.plot(joint_df["t"], joint_df["error"])
    ax2.set_ylabel("Error [rad]")
    ax2.grid(True)

    ax3 = fig.add_subplot(4, 1, 3)
    ax3.plot(joint_df["t"], joint_df["actual_velocity"])
    ax3.set_ylabel("Velocity [rad/s]")
    ax3.grid(True)

    ax4 = fig.add_subplot(4, 1, 4)
    ax4.plot(joint_df["t"], joint_df["actual_effort"])
    ax4.set_ylabel("Effort [Nm]")
    ax4.set_xlabel("Time [s]")
    ax4.grid(True)

    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, f"{joint_name}_timeseries.png"), dpi=150)
    plt.close(fig)


def plot_joint_summary(df: pd.DataFrame, outdir: str):
    stats = (
        df.groupby("joint_name")
        .agg(
            error_mean=("error", "mean"),
            error_rms=("error", lambda x: (x.pow(2).mean()) ** 0.5),
            velocity_abs_mean=("actual_velocity", lambda x: x.abs().mean()),
            effort_abs_mean=("actual_effort", lambda x: x.abs().mean()),
            n=("joint_name", "count"),
        )
        .reset_index()
        .sort_values("joint_name")
    )

    os.makedirs(outdir, exist_ok=True)
    stats.to_csv(os.path.join(outdir, "joint_summary.csv"), index=False)

    fig = plt.figure(figsize=(12, 5))
    ax = fig.add_subplot(1, 1, 1)
    ax.bar(stats["joint_name"], stats["error_rms"])
    ax.set_ylabel("RMS Error [rad]")
    ax.set_title("Per-joint RMS tracking error")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "joint_error_rms.png"), dpi=150)
    plt.close(fig)

    fig = plt.figure(figsize=(12, 5))
    ax = fig.add_subplot(1, 1, 1)
    ax.bar(stats["joint_name"], stats["effort_abs_mean"])
    ax.set_ylabel("Mean |Effort| [Nm]")
    ax.set_title("Per-joint mean absolute effort")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "joint_effort_mean_abs.png"), dpi=150)
    plt.close(fig)

    print(f"Saved summary CSV to {os.path.join(outdir, 'joint_summary.csv')}")


def plot_condition_summary(df: pd.DataFrame, outdir: str):
    if "period" not in df.columns or "amplitude_ratio" not in df.columns:
        print("[INFO] period / amplitude_ratio columns not found, skip condition summary.")
        return

    cond_stats = (
        df.groupby(["joint_name", "period", "amplitude_ratio"])
        .agg(
            error_rms=("error", lambda x: (x.pow(2).mean()) ** 0.5),
            effort_abs_mean=("actual_effort", lambda x: x.abs().mean()),
            n=("joint_name", "count"),
        )
        .reset_index()
    )

    cond_stats.to_csv(os.path.join(outdir, "condition_summary.csv"), index=False)

    for joint_name, joint_df in cond_stats.groupby("joint_name"):
        fig = plt.figure(figsize=(8, 5))
        ax = fig.add_subplot(1, 1, 1)

        for ratio, ratio_df in joint_df.groupby("amplitude_ratio"):
            ratio_df = ratio_df.sort_values("period")
            ax.plot(
                ratio_df["period"],
                ratio_df["error_rms"],
                marker="o",
                label=f"ratio={ratio}"
            )

        ax.set_title(f"{joint_name} - RMS Error vs Period")
        ax.set_xlabel("Period [s]")
        ax.set_ylabel("RMS Error [rad]")
        ax.grid(True)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"{joint_name}_error_vs_period.png"), dpi=150)
        plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        type=str,
        default="/home/songhat/Downloads/X2_URDF-v1.3.0/X2_URDF-v1.3.0/actuator_data.csv",
        help="path to actuator_data.csv",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="/home/songhat/Downloads/X2_URDF-v1.3.0/X2_URDF-v1.3.0/viz",
        help="output directory for figures",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    df = pd.read_csv(args.csv)
    df = add_derived_columns(df)

    os.makedirs(args.outdir, exist_ok=True)

    plot_joint_summary(df, args.outdir)
    plot_condition_summary(df, args.outdir)

    for joint_name in sorted(df["joint_name"].dropna().unique()):
        plot_single_joint(df, joint_name, args.outdir)

    print(f"All plots saved to: {args.outdir}")


if __name__ == "__main__":
    main()
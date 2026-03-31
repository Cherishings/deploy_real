#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import pickle as pkl

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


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
        default="/home/songhat/Downloads/X2_URDF-v1.3.0/X2_URDF-v1.3.0/app/resources",
        help="directory to save motor_data.pkl and scaler.pkl",
    )
    parser.add_argument(
        "--use-joint-index",
        action="store_true",
        default=True,
        help="include joint_index as an input feature",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.csv)

    required_cols = [
        "joint_index",
        "actual_delta_from_init",
        "actual_velocity",
        "desired_delta_from_init",
        "stiffness",
        "damping",
        "actual_effort",
    ]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    df = df[required_cols].copy()
    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    input_columns = [
        "actual_delta_from_init",
        "actual_velocity",
        "desired_delta_from_init",
        "stiffness",
        "damping",
    ]

    if args.use_joint_index:
        input_columns = ["joint_index"] + input_columns

    output_columns = ["actual_effort"]

    X = df[input_columns].to_numpy(dtype=np.float32)
    y = df[output_columns].to_numpy(dtype=np.float32)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32)

    rawdata = {
        "input_data": X_scaled,
        "output_data": y,
    }

    motor_data_path = os.path.join(args.outdir, "motor_data.pkl")
    scaler_path = os.path.join(args.outdir, "scaler.pkl")

    with open(motor_data_path, "wb") as f:
        pkl.dump(rawdata, f)

    with open(scaler_path, "wb") as f:
        pkl.dump(
            {
                "scaler": scaler,
                "use_scale": True,
                "input_columns": input_columns,
                "output_columns": output_columns,
            },
            f,
        )

    print(f"Saved motor data to: {motor_data_path}")
    print(f"Saved scaler to:     {scaler_path}")
    print(f"Num samples:         {len(df)}")
    print(f"Input columns:       {input_columns}")
    print(f"Output columns:      {output_columns}")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import pickle as pkl
import argparse
import warnings

import numpy as np
from sklearn.metrics import r2_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam


class ActuatorDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data["motor_states"])

    def __getitem__(self, idx):
        return {k: v[idx] for k, v in self.data.items()}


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


class EarlyStopping:
    def __init__(self, save_path, patience=10, verbose=True, delta=0.0):
        self.save_path = save_path
        self.patience = patience
        self.verbose = verbose
        self.delta = delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf

    def __call__(self, val_loss, model):
        score = -float(val_loss)

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            print(f"Validation loss improved ({self.val_loss_min:.6f} -> {float(val_loss):.6f}), saving model...")
        torch.save(model.state_dict(), os.path.join(self.save_path, "actuator.pt"))
        model_scripted = torch.jit.script(model.cpu())
        model_scripted.save(os.path.join(self.save_path, "actuator.pth"))
        self.val_loss_min = float(val_loss)


class Trainer:
    def __init__(self, datafile_dir, device="cpu", epochs=300, batch_size=256):
        self.datafile_dir = datafile_dir
        self.device = device
        self.epochs = epochs
        self.batch_size = batch_size

    def load_data(self):
        data_path = os.path.join(self.datafile_dir, "motor_data.pkl")
        scaler_path = os.path.join(self.datafile_dir, "scaler.pkl")

        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Missing file: {data_path}")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Missing file: {scaler_path}")

        with open(data_path, "rb") as f:
            rawdata = pkl.load(f)

        with open(scaler_path, "rb") as f:
            scaler_dict = pkl.load(f)

        self.scaler = scaler_dict
        self.xs = torch.tensor(rawdata["input_data"], dtype=torch.float32)
        self.ys = torch.tensor(rawdata["output_data"], dtype=torch.float32)

        num_data = self.xs.shape[0]
        num_train = int(num_data * 0.8)
        num_valid = int(num_data * 0.1)
        num_test = num_data - num_train - num_valid

        dataset = ActuatorDataset({
            "motor_states": self.xs,
            "motor_outputs": self.ys,
        })

        train_set, valid_set, test_set = torch.utils.data.random_split(
            dataset, [num_train, num_valid, num_test]
        )

        self.train_loader = DataLoader(train_set, batch_size=self.batch_size, shuffle=True)
        self.valid_loader = DataLoader(valid_set, batch_size=self.batch_size, shuffle=False)
        self.test_loader = DataLoader(test_set, batch_size=self.batch_size, shuffle=False)

        print(f"Loaded data from: {data_path}")
        print(f"Input shape:  {self.xs.shape}")
        print(f"Output shape: {self.ys.shape}")

    def train(self):
        model = ActuatorNet(
            in_dim=self.xs.shape[1],
            units=100,
            layers=4,
            out_dim=1 if len(self.ys.shape) < 2 else self.ys.shape[1],
            act="softsign",
        ).to(self.device)

        optimizer = Adam(model.parameters(), lr=8e-4, eps=1e-8, weight_decay=0.0)
        early_stop = EarlyStopping(save_path=self.datafile_dir, patience=10, verbose=True)

        for epoch in range(self.epochs):
            model.train()
            train_loss_sum = 0.0
            train_count = 0

            for batch in self.train_loader:
                x = batch["motor_states"].to(self.device)
                y = batch["motor_outputs"].to(self.device)

                pred = model(x)
                loss = ((pred - y) ** 2).mean()

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                train_loss_sum += float(loss.detach().cpu())
                train_count += 1

            train_loss = train_loss_sum / max(train_count, 1)

            model.eval()
            valid_loss_sum = 0.0
            valid_r2_sum = 0.0
            valid_count = 0

            with torch.no_grad():
                for batch in self.valid_loader:
                    x = batch["motor_states"].to(self.device)
                    y = batch["motor_outputs"].to(self.device)

                    pred = model(x)
                    loss = ((pred - y) ** 2).mean()

                    valid_loss_sum += float(loss.detach().cpu())
                    valid_r2_sum += r2_score(y.cpu().numpy(), pred.cpu().numpy())
                    valid_count += 1

            valid_loss = valid_loss_sum / max(valid_count, 1)
            valid_r2 = valid_r2_sum / max(valid_count, 1)

            print(
                f"epoch {epoch:04d} | "
                f"train_loss {train_loss:.6f} | "
                f"valid_loss {valid_loss:.6f} | "
                f"valid_r2 {valid_r2:.6f}"
            )

            early_stop(valid_loss, model)
            if early_stop.early_stop:
                print("Early stopping triggered.")
                break

        self.model = model
        return model

    def evaluate(self):
        best_model = ActuatorNet(
            in_dim=self.xs.shape[1],
            units=100,
            layers=4,
            out_dim=1 if len(self.ys.shape) < 2 else self.ys.shape[1],
            act="softsign",
        )
        best_model.load_state_dict(torch.load(os.path.join(self.datafile_dir, "actuator.pt"), map_location=self.device))
        best_model = best_model.to(self.device)
        best_model.eval()

        pred_all = []
        y_all = []

        with torch.no_grad():
            for batch in self.test_loader:
                x = batch["motor_states"].to(self.device)
                y = batch["motor_outputs"].to(self.device)
                pred = best_model(x)
                pred_all.append(pred.cpu())
                y_all.append(y.cpu())

        pred_all = torch.cat(pred_all, dim=0).numpy()
        y_all = torch.cat(y_all, dim=0).numpy()

        test_mse = ((pred_all - y_all) ** 2).mean()
        test_r2 = r2_score(y_all, pred_all)

        print(f"test_mse: {test_mse:.6f}")
        print(f"test_r2:  {test_r2:.6f}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datafile-dir",
        type=str,
        default="/home/songhat/Downloads/X2_URDF-v1.3.0/X2_URDF-v1.3.0/app/resources",
        help="directory containing motor_data.pkl and scaler.pkl",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=256)
    return parser.parse_args()


def main():
    args = parse_args()

    if "cuda" in args.device and not torch.cuda.is_available():
        warnings.warn(f"{args.device} not available, fallback to cpu")
        args.device = "cpu"

    trainer = Trainer(
        datafile_dir=args.datafile_dir,
        device=args.device,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    trainer.load_data()
    trainer.train()
    trainer.evaluate()


if __name__ == "__main__":
    main()
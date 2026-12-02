"""M2 single-network emulator: MSE point regression for T-A and logits for T-B."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from bowling_uq import data
from bowling_uq.losses import categorical_nll
from bowling_uq.models.base import Categorical, Emulator, GaussianMixture
from bowling_uq.models.nets import NET_DEFAULTS, mlp, train_net


class M2(Emulator):
    """One MLP per task; T-A adds a constant validation-error variance."""

    name = "m2"
    tasks = ("A", "B")
    DEFAULTS = dict(NET_DEFAULTS)

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, seed: int) -> dict:
        hp = self.hparams
        self.x_norm = data.Normaliser.fit(X)
        Xt = torch.tensor(self.x_norm.transform(X), dtype=torch.float32)
        Xv = torch.tensor(self.x_norm.transform(X_val), dtype=torch.float32)
        torch.manual_seed(seed)
        if self.task == "A":
            self.y_norm = data.Normaliser.fit(y)
            Yt = torch.tensor(self.y_norm.transform(y), dtype=torch.float32)
            Yv = torch.tensor(self.y_norm.transform(y_val), dtype=torch.float32)
            self.net = mlp(X.shape[1], 2, int(hp["hidden"]), int(hp["layers"]))
            info = train_net(
                self.net,
                lambda out, target: F.mse_loss(out, target),
                Xt,
                Yt,
                Xv,
                Yv,
                seed,
                float(hp["lr"]),
                int(hp["batch_size"]),
                int(hp["max_epochs"]),
                int(hp["patience"]),
                float(hp["weight_decay"]),
            )
            with torch.no_grad():
                pred_z = self.net(Xv).numpy()
            pred = pred_z * self.y_norm.std + self.y_norm.mean
            self.var_ = np.maximum(((pred - y_val) ** 2).mean(axis=0), 1e-12)
        else:
            Yt = torch.tensor(np.asarray(y, dtype=np.int64), dtype=torch.long)
            Yv = torch.tensor(np.asarray(y_val, dtype=np.int64), dtype=torch.long)
            self.net = mlp(X.shape[1], 11, int(hp["hidden"]), int(hp["layers"]))
            info = train_net(
                self.net,
                categorical_nll,
                Xt,
                Yt,
                Xv,
                Yv,
                seed,
                float(hp["lr"]),
                int(hp["batch_size"]),
                int(hp["max_epochs"]),
                int(hp["patience"]),
                float(hp["weight_decay"]),
            )
        return info

    def predict(self, X: np.ndarray) -> GaussianMixture | Categorical:
        Xt = torch.tensor(self.x_norm.transform(X), dtype=torch.float32)
        with torch.no_grad():
            out = self.net(Xt)
            if self.task == "B":
                return Categorical(torch.softmax(out, dim=1).numpy().astype(np.float64))
            mean_z = out.numpy().astype(np.float64)
        mean = mean_z * self.y_norm.std + self.y_norm.mean
        n, d = mean.shape
        var = np.broadcast_to(self.var_, (n, d)).copy()
        return GaussianMixture(mean[:, None, :], var[:, None, :])

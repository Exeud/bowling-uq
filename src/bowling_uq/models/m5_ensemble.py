"""M5 deep ensemble: independent Gaussian or categorical members with seeded initialisation."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from bowling_uq import data
from bowling_uq.losses import categorical_nll, gaussian_nll
from bowling_uq.models.base import Categorical, Emulator, GaussianMixture
from bowling_uq.models.nets import NET_DEFAULTS, mlp, train_net
from bowling_uq.seeding import rng_for


class M5(Emulator):
    """K-member ensemble; task-A members predict mean and variance, task-B members predict logits."""

    name = "m5"
    tasks = ("A", "B")
    DEFAULTS = {"k": 5, **NET_DEFAULTS}

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, seed: int) -> dict:
        hp = self.hparams
        self.x_norm = data.Normaliser.fit(X)
        Xt = torch.tensor(self.x_norm.transform(X), dtype=torch.float32)
        Xv = torch.tensor(self.x_norm.transform(X_val), dtype=torch.float32)
        self.members = []
        infos = []
        k_members = int(hp["k"])
        if self.task == "A":
            self.y_norm = data.Normaliser.fit(y)
            Yt = torch.tensor(self.y_norm.transform(y), dtype=torch.float32)
            Yv = torch.tensor(self.y_norm.transform(y_val), dtype=torch.float32)
            d_out = 4

            def loss(out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                var = F.softplus(out[:, 2:]) + 1e-6
                return gaussian_nll(out[:, :2], var, target)

        else:
            Yt = torch.tensor(np.asarray(y, dtype=np.int64), dtype=torch.long)
            Yv = torch.tensor(np.asarray(y_val, dtype=np.int64), dtype=torch.long)
            d_out = 11
            loss = categorical_nll

        for member in range(k_members):
            member_seed = int(rng_for(seed, 4, member).integers(2**31))
            torch.manual_seed(member_seed)
            net = mlp(X.shape[1], d_out, int(hp["hidden"]), int(hp["layers"]))
            info = train_net(
                net,
                loss,
                Xt,
                Yt,
                Xv,
                Yv,
                member_seed,
                float(hp["lr"]),
                int(hp["batch_size"]),
                int(hp["max_epochs"]),
                int(hp["patience"]),
                float(hp["weight_decay"]),
            )
            self.members.append(net)
            infos.append(info)
        return {
            "train_s": sum(i["train_s"] for i in infos),
            "epochs": sum(i["epochs"] for i in infos),
            "member_epochs": [i["epochs"] for i in infos],
            "best_val_loss": [i["best_val_loss"] for i in infos],
            "n_params": sum(i["n_params"] for i in infos),
            "history": [
                {"member": member, **row} for member, info in enumerate(infos) for row in info["history"]
            ],
        }

    def predict(self, X: np.ndarray) -> GaussianMixture | Categorical:
        Xt = torch.tensor(self.x_norm.transform(X), dtype=torch.float32)
        with torch.no_grad():
            if self.task == "B":
                probs = [torch.softmax(net(Xt), dim=1).numpy().astype(np.float64) for net in self.members]
                return Categorical(np.stack(probs, axis=1).mean(axis=1))
            outs = [net(Xt).numpy().astype(np.float64) for net in self.members]
        means_z = np.stack([out[:, :2] for out in outs], axis=1)
        vars_z = np.stack([(F.softplus(torch.tensor(out[:, 2:])) + 1e-6).numpy() for out in outs], axis=1)
        mean = means_z * self.y_norm.std + self.y_norm.mean
        var = vars_z * self.y_norm.std**2
        return GaussianMixture(mean, var)

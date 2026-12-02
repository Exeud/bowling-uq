r"""M3 exact Gaussian-process emulator for task A.

One independent ARD-RBF GP per output dimension. For inputs standardised to zero mean and unit
variance, the kernel is ``k(x,x') = s^2 exp(-0.5 sum_d (x_d-x'_d)^2 / l_d^2)`` with independent
observation noise ``sigma_n^2`` and jitter ``1e-6``. Hyperparameters are optimised in log space by
Adam using the exact negative log marginal likelihood

``0.5 y^T K^-1 y + 0.5 log|K| + (n/2) log(2 pi)``.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from bowling_uq import data
from bowling_uq.models.base import Emulator, GaussianMixture
from bowling_uq.seeding import rng_for


class M3(Emulator):
    """Exact independent GPs, implemented directly with torch Cholesky factorisations."""

    name = "m3"
    tasks = ("A",)
    DEFAULTS = {"lr": 0.05, "iters": 200, "max_rows": 1000}

    @staticmethod
    def _kernel(A: torch.Tensor, B: torch.Tensor, length: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
        scaled = (A[:, None, :] - B[None, :, :]) / length
        return s2 * torch.exp(-0.5 * scaled.square().sum(dim=2))

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, seed: int) -> dict:
        start = time.perf_counter()
        hp = self.hparams
        self.x_norm = data.Normaliser.fit(X)
        self.y_norm = data.Normaliser.fit(y)
        Z = torch.tensor(self.x_norm.transform(X), dtype=torch.float64)
        Y = torch.tensor(self.y_norm.transform(y), dtype=torch.float64)
        if len(Z) > int(hp["max_rows"]):
            idx = rng_for(seed, 5).choice(len(Z), size=int(hp["max_rows"]), replace=False)
            Z, Y = Z[idx], Y[idx]
        self.Z_train = Z
        n, d_in = Z.shape
        d_out = Y.shape[1]
        log_length = torch.zeros((d_out, d_in), dtype=torch.float64, requires_grad=True)
        log_s2 = torch.zeros(d_out, dtype=torch.float64, requires_grad=True)
        log_noise = torch.full((d_out,), math.log(0.1), dtype=torch.float64, requires_grad=True)
        params = [log_length, log_s2, log_noise]

        def nlml() -> torch.Tensor:
            total = torch.zeros((), dtype=torch.float64)
            for j in range(d_out):
                length = log_length[j].exp()
                s2 = log_s2[j].exp()
                noise = log_noise[j].exp()
                K = self._kernel(Z, Z, length, s2) + (noise + 1e-6) * torch.eye(n, dtype=torch.float64)
                L = torch.linalg.cholesky(K)
                alpha = torch.cholesky_solve(Y[:, j : j + 1], L)
                total = (
                    total
                    + 0.5 * Y[:, j] @ alpha[:, 0]
                    + L.diagonal().log().sum()
                    + 0.5 * n * math.log(2 * math.pi)
                )
            return total

        init_nlml = float(nlml().item())
        opt = torch.optim.Adam(params, lr=float(hp["lr"]))
        history = []
        for iteration in range(int(hp["iters"])):
            opt.zero_grad()
            loss = nlml()
            loss.backward()
            opt.step()
            history.append({"iter": iteration, "nlml": float(loss.item())})
        final_nlml = float(nlml().item())

        self.lengthscale_ = log_length.detach().exp().numpy().copy()
        self.signal_var_ = log_s2.detach().exp().numpy().copy()
        self.noise_var_ = log_noise.detach().exp().numpy().copy()
        self.noise_std_physical_ = np.sqrt(self.noise_var_) * self.y_norm.std
        self.alpha_ = []
        self.chol_ = []
        with torch.no_grad():
            for j in range(d_out):
                K = self._kernel(
                    Z,
                    Z,
                    torch.tensor(self.lengthscale_[j], dtype=torch.float64),
                    torch.tensor(self.signal_var_[j], dtype=torch.float64),
                )
                K = K + (float(self.noise_var_[j]) + 1e-6) * torch.eye(n, dtype=torch.float64)
                L = torch.linalg.cholesky(K)
                self.chol_.append(L)
                self.alpha_.append(torch.cholesky_solve(Y[:, j : j + 1], L)[:, 0])
        return {
            "train_s": time.perf_counter() - start,
            "iters": int(hp["iters"]),
            "n_params": (d_in + 2) * d_out,
            "n_train_used": n,
            "init_nlml": init_nlml,
            "final_nlml": final_nlml,
            "history": history,
        }

    def _predict_standardised(self, X: np.ndarray, noise: bool) -> tuple[np.ndarray, np.ndarray]:
        Znew = torch.tensor(self.x_norm.transform(X), dtype=torch.float64)
        means = []
        variances = []
        with torch.no_grad():
            for j in range(self.y_norm.mean.shape[0]):
                length = torch.tensor(self.lengthscale_[j], dtype=torch.float64)
                s2_value = float(self.signal_var_[j])
                Ks = self._kernel(self.Z_train, Znew, length, torch.tensor(s2_value, dtype=torch.float64))
                mean = Ks.T @ self.alpha_[j]
                v = torch.linalg.solve_triangular(self.chol_[j], Ks, upper=False)
                latent = torch.clamp(s2_value - v.square().sum(dim=0), min=1e-12)
                var = latent + (float(self.noise_var_[j]) if noise else 0.0)
                means.append(mean.numpy())
                variances.append(var.numpy())
        return np.stack(means, axis=1), np.stack(variances, axis=1)

    def _physical(self, X: np.ndarray, noise: bool) -> GaussianMixture:
        mean_z, var_z = self._predict_standardised(X, noise)
        mean = mean_z * self.y_norm.std + self.y_norm.mean
        var = var_z * self.y_norm.std**2
        return GaussianMixture(mean[:, None, :], var[:, None, :])

    def predict(self, X: np.ndarray) -> GaussianMixture:
        """Predict observation mean and variance, including ``sigma_n^2``."""
        return self._physical(X, noise=True)

    def predict_latent(self, X: np.ndarray) -> GaussianMixture:
        """Predict latent mean and variance, excluding ``sigma_n^2``."""
        return self._physical(X, noise=False)

"""Design of simulator runs: Sobol design points x seeded repeats under a named noise model.

Writes a dataset directory for the Unity harness (technical plan §1, §3.3, §4)::

    data/<dataset_id>/sim_settings.json   harness settings (defaults + config overrides)
    data/<dataset_id>/inputs.jsonl        one complete row per run (realised + nominal release)
    data/<dataset_id>/design.json         the config, versions and hashes that produced them

Unity then adds ``outputs.jsonl`` and ``manifest.json``. Datasets are immutable: an existing
directory is never overwritten unless ``--force`` is given.

Design: a scrambled Sobol sequence (``scipy.stats.qmc``) over the box, taken as the first
``n_design`` points of a 2^m sequence. Noise: every run's draws come from
``rng_for(seed, 1, design_id, repeat_idx)``, so they do not depend on ``n_design``, ``repeats`` or
the order of generation. Values are float64 in the file; Unity reads them as float32.

Aimed designs reinterpret the Sobol ``theta`` coordinate as a target lateral position at the
head-pin plane. The closed-form physics prior is inverted for each design point so its predicted
entry position matches that target, with the symmetric ``box.theta`` interval acting as the clip
limit. Release noise is then applied to the solved nominal angle exactly as for an unaimed design.

Usage::

    python -m bowling_uq.design configs/design_mvp.yaml [--out-root data] [--force]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import yaml
from scipy.optimize import brentq
from scipy.stats import qmc

from bowling_uq import __version__
from bowling_uq.physics_prior import Lane as PriorLane
from bowling_uq.physics_prior import predict
from bowling_uq.schema import (
    RELEASE_KEYS,
    Deck,
    Lane,
    Release,
    RunInput,
    SchemaError,
    check_override_keys,
    write_jsonl,
)
from bowling_uq.seeding import rng_for

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS = REPO_ROOT / "configs" / "sim_settings_default.json"

#: Noise models (plan §4.2): which perturbation components each one switches on.
NOISE_MODELS: dict[str, tuple[str, ...]] = {
    "none": (),
    "release": ("release",),
    "deck": ("deck",),
    "both": ("release", "deck"),
    "lane": ("lane",),
    "all": ("release", "deck", "lane"),
}

#: Noise magnitudes (plan §4.2), SI. Overridable per config under ``noise_params``.
DEFAULT_NOISE_PARAMS: dict[str, Any] = {
    "release_sigma": {"v": 0.1, "x0": 0.01, "h0": 0.01, "theta": math.radians(0.2), "omega_z": 1.0},
    "spot_sigma": 0.003,
    "pin_mass_range": [1.53, 1.64],
    "mu_oil_scale_sigma": 0.05,
}

#: Physical limits applied after noise (recorded as clip counts in design.json).
RELEASE_MIN = {"v": 0.1, "h0": 0.0, "omega_z": 0.0}


@dataclass
class DesignConfig:
    dataset_id: str
    seed: int
    n_design: int
    repeats: int
    noise: str
    box: dict[str, list[float]]
    aim: dict[str, Any] = field(default_factory=dict)
    sim: dict[str, Any] = field(default_factory=dict)
    noise_params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> DesignConfig:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        unknown = set(raw) - {f.name for f in cls.__dataclass_fields__.values()}
        if unknown:
            raise SchemaError(f"{path}: unknown config key(s) {sorted(unknown)}")
        cfg = cls(**raw)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if not self.dataset_id or any(c in self.dataset_id for c in "/\\ "):
            raise SchemaError(f"dataset_id {self.dataset_id!r} must be a plain folder name")
        if self.n_design < 1 or self.repeats < 1:
            raise SchemaError("n_design and repeats must be >= 1")
        if self.noise not in NOISE_MODELS:
            raise SchemaError(f"noise {self.noise!r} is not one of {sorted(NOISE_MODELS)}")
        if set(self.box) != set(RELEASE_KEYS):
            raise SchemaError(f"box must have exactly the keys {list(RELEASE_KEYS)}")
        for key, (lo, hi) in self.box.items():
            if not lo <= hi:
                raise SchemaError(f"box.{key}: lower bound above upper bound")
        if self.aim:
            unknown = set(self.aim) - {"entry_x"}
            if unknown:
                raise SchemaError(f"aim: unknown key(s) {sorted(unknown)}")
            try:
                aim_lo, aim_hi = self.aim["entry_x"]
            except (KeyError, TypeError, ValueError) as e:
                raise SchemaError("aim.entry_x must be [lo, hi]") from e
            if not aim_lo <= aim_hi:
                raise SchemaError("aim.entry_x: lower bound above upper bound")
            theta_lo, theta_hi = self.box["theta"]
            if theta_lo != -theta_hi or theta_hi <= 0:
                raise SchemaError("aimed designs require box.theta to be symmetric [-L, L] with L > 0")
        check_override_keys(DEFAULT_NOISE_PARAMS, self.noise_params, "noise_params")

    def resolved_noise_params(self) -> dict[str, Any]:
        params = copy.deepcopy(DEFAULT_NOISE_PARAMS)
        _deep_update(params, self.noise_params)
        return params


def _deep_update(base: dict[str, Any], over: dict[str, Any]) -> None:
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value


def sobol_points(n: int, box: dict[str, list[float]], seed: int) -> np.ndarray:
    """The first ``n`` points of a scrambled 2^m Sobol sequence, scaled to the box (n x 5)."""
    m = max(0, math.ceil(math.log2(n)))
    unit = qmc.Sobol(d=len(RELEASE_KEYS), scramble=True, seed=seed).random_base2(m)[:n]
    lo = np.array([box[k][0] for k in RELEASE_KEYS])
    hi = np.array([box[k][1] for k in RELEASE_KEYS])
    return qmc.scale(unit, lo, hi) if np.all(hi > lo) else lo + unit * (hi - lo)


def aim_theta(
    v: float, x0: float, h0: float, omega_z: float, target_x: float, limit: float
) -> tuple[float, bool]:
    """Solve the prior's head-pin entry position for ``theta``, clipped to ``±limit``."""
    lane = PriorLane(side_limit=math.inf)

    def residual(theta: float) -> float:
        entry_x = predict(v, x0, h0, theta, omega_z, lane=lane).entry_x
        if entry_x is None:
            raise RuntimeError("physics prior did not reach the head-pin plane")
        return entry_x - target_x

    if residual(-limit) > 0:
        return -limit, True
    if residual(limit) < 0:
        return limit, True
    return float(brentq(residual, -limit, limit, xtol=1e-9)), False


def sim_settings(cfg: DesignConfig, defaults_path: Path = DEFAULT_SETTINGS) -> dict[str, Any]:
    """Unity defaults (written by the harness) + the config's overrides + the noise model name."""
    with open(defaults_path, encoding="utf-8") as f:
        settings = json.load(f)
    check_override_keys(settings, cfg.sim)
    _deep_update(settings, copy.deepcopy(cfg.sim))
    settings["noise_model"] = cfg.noise
    return settings


def generate(cfg: DesignConfig) -> tuple[list[RunInput], dict[str, int]]:
    """All runs for the config, plus counts of noise values clipped to physical limits."""
    components = NOISE_MODELS[cfg.noise]
    params = cfg.resolved_noise_params()
    sigma = params["release_sigma"]
    m_lo, m_hi = params["pin_mass_range"]
    clipped = dict.fromkeys(RELEASE_MIN, 0)
    rows: list[RunInput] = []
    aimed = bool(cfg.aim)
    design_box = dict(cfg.box)
    if aimed:
        design_box["theta"] = list(cfg.aim["entry_x"])
        clipped["theta_aim"] = 0

    for design_id, point in enumerate(sobol_points(cfg.n_design, design_box, cfg.seed)):
        values = {k: float(v) for k, v in zip(RELEASE_KEYS, point, strict=True)}
        if aimed:
            limit = cfg.box["theta"][1]
            values["theta"], hit_limit = aim_theta(
                values["v"], values["x0"], values["h0"], values["omega_z"], values["theta"], limit
            )
            if hit_limit:
                clipped["theta_aim"] += 1
        nominal = Release(**values)
        for repeat in range(cfg.repeats):
            rng = rng_for(cfg.seed, 1, design_id, repeat)
            release = nominal
            deck = lane = None
            if "release" in components:
                values = {k: getattr(nominal, k) + float(rng.normal(0.0, sigma[k])) for k in RELEASE_KEYS}
                for k, lo in RELEASE_MIN.items():
                    if values[k] < lo:
                        values[k] = lo
                        clipped[k] += 1
                release = Release(**values)
            if "deck" in components:
                deck = Deck(
                    dx=[float(x) for x in rng.normal(0.0, params["spot_sigma"], 10)],
                    dz=[float(x) for x in rng.normal(0.0, params["spot_sigma"], 10)],
                    mass=[float(x) for x in rng.uniform(m_lo, m_hi, 10)],
                )
            if "lane" in components:
                lane = Lane(mu_oil_scale=max(0.0, 1.0 + float(rng.normal(0.0, params["mu_oil_scale_sigma"]))))
            row = RunInput(design_id * cfg.repeats + repeat, design_id, repeat, release, nominal, deck, lane)
            row.validate()
            rows.append(row)
    return rows, clipped


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def write_dataset(cfg: DesignConfig, out_root: str | Path, force: bool = False) -> Path:
    """Writes sim_settings.json, inputs.jsonl and design.json; returns the dataset directory."""
    out = Path(out_root) / cfg.dataset_id
    if out.exists() and any(out.iterdir()) and not force:
        raise FileExistsError(f"{out} exists and datasets are immutable (use --force to replace)")
    out.mkdir(parents=True, exist_ok=True)
    for stale in ("outputs.jsonl", "manifest.json"):
        if (out / stale).exists():
            (out / stale).unlink()  # outputs of the previous inputs would no longer match

    rows, clipped = generate(cfg)
    settings = sim_settings(cfg)
    with open(out / "sim_settings.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(settings, indent=2) + "\n")
    write_jsonl(out / "inputs.jsonl", rows)
    config_meta = {k: getattr(cfg, k) for k in cfg.__dataclass_fields__ if k != "aim" or cfg.aim}
    meta = {
        "schema": "bowling-uq.design.v1",
        "config": config_meta,
        "noise_components": list(NOISE_MODELS[cfg.noise]),
        "noise_params": cfg.resolved_noise_params(),
        "n_runs": len(rows),
        "clipped": clipped,
        "inputs_sha256": _sha256(out / "inputs.jsonl"),
        "settings_sha256": _sha256(out / "sim_settings.json"),
        "bowling_uq_version": __version__,
        "bowling_uq_commit": _git_commit(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    with open(out / "design.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(meta, indent=2) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("config", help="design YAML, e.g. configs/design_mvp.yaml")
    parser.add_argument("--out-root", default=str(REPO_ROOT / "data"))
    parser.add_argument("--force", action="store_true", help="replace an existing dataset directory")
    args = parser.parse_args(argv)
    cfg = DesignConfig.load(args.config)
    out = write_dataset(cfg, args.out_root, args.force)
    print(f"wrote {cfg.n_design} x {cfg.repeats} runs (noise '{cfg.noise}') to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

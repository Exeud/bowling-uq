"""End-to-end evaluate + figures + tables on the smoke training matrix (WP5)."""

import importlib.util
import sys

import pandas as pd

from bowling_uq import evaluate, figures, train
from bowling_uq.train import REPO_ROOT

START, END = "<!-- tables:start -->", "<!-- tables:end -->"


def _load_make_tables():
    spec = importlib.util.spec_from_file_location("make_tables", REPO_ROOT / "scripts" / "make_tables.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_evaluate_figures_tables_end_to_end(tmp_path):
    runs = tmp_path / "runs"
    assert train.main([str(REPO_ROOT / "configs" / "train_smoke.yaml"), "--out", str(runs)]) == 0
    runs_root = runs / "smoke"
    run_dirs = [p for p in runs_root.iterdir() if p.is_dir()]
    n_a = sum(1 for p in run_dirs if p.name.startswith("A_"))
    n_b = sum(1 for p in run_dirs if p.name.startswith("B_"))
    assert n_a and n_b

    res = tmp_path / "res"
    evaluate.evaluate_all(runs_root, res)

    ma = pd.read_csv(res / "metrics_A.csv")
    mb = pd.read_csv(res / "metrics_B.csv")
    assert len(ma) == n_a * 2 and len(mb) == n_b
    for col in ("nll", "crps", "cov90", "pit_ece", "cov90_noise_t1", "cov90_m5sd_t1", "eval_commit"):
        assert col in ma.columns
    for col in ("log_score", "rps", "strike_ece", "kl_emp", "eval_commit"):
        assert col in mb.columns
    for col in ("cov50", "cov80", "cov90", "cov95", "cov90_noise_t1", "cov90_pred_t1", "cov90_m5sd_t1"):
        assert ma[col].dropna().between(0, 1).all()
    assert mb["strike_ece"].between(0, 1).all()
    assert set(ma["target"]) == {"entry_x", "entry_angle"}
    assert (res / "summary_A.csv").exists() and (res / "summary_B.csv").exists()

    args = ["--results", str(res), "--runs", str(runs_root), "--out", str(tmp_path / "figs")]
    assert figures.main(args) == 0

    make_tables = _load_make_tables()
    readme = tmp_path / "README.md"
    readme.write_text(f"# bowling-uq\n\n{START}\nOLD\n{END}\n", encoding="utf-8")
    assert make_tables.main(["--results", str(res), "--readme", str(readme)]) == 0
    text = readme.read_text(encoding="utf-8")
    assert "OLD" not in text and "### T1a" in text
    assert "### T1a" in (res / "tables.md").read_text(encoding="utf-8")

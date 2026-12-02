"""End-to-end config-driven training artifacts on the committed sample (WP4)."""

import json
from pathlib import Path

import numpy as np
import pytest

from bowling_uq import train
from bowling_uq.schema import SchemaError


def write_config(path: Path):
    path.write_text(
        """name: testrun
dataset: data/sample
out: results/runs
tasks: [A, B]
models: [m0, m2, m5, m3]
splits:
  - {kind: iid}
n_train: [null]
seeds: [0]
hparams:
  m2: {hidden: 8, max_epochs: 2, patience: 2, batch_size: 32}
  m5: {k: 2, hidden: 8, max_epochs: 2, patience: 2, batch_size: 32}
  m3: {iters: 3}
""",
        encoding="utf-8",
    )


def test_train_cli_writes_layout_and_skips_existing_runs(tmp_path, capsys):
    config = tmp_path / "train.yaml"
    write_config(config)
    out = tmp_path / "runs"
    assert train.main([str(config), "--out", str(out)]) == 0
    root = out / "testrun"
    expected = {
        "A_m0_iid_nall_s0",
        "A_m2_iid_nall_s0",
        "A_m5_iid_nall_s0",
        "A_m3_iid_nall_s0",
        "B_m0_iid_nall_s0",
        "B_m2_iid_nall_s0",
        "B_m5_iid_nall_s0",
    }
    assert {p.name for p in root.iterdir() if p.is_dir()} == expected
    assert not (root / "B_m3_iid_nall_s0").exists()
    assert "m3 does not support task B" in capsys.readouterr().out

    for run in expected:
        assert (root / run / "meta.json").exists()
        assert (root / run / "split.json").exists()
        assert (root / run / "preds.npz").exists()
        meta = json.loads((root / run / "meta.json").read_text())
        assert meta["dataset"]["dataset_id"] == "sample"
        assert meta["dataset"]["outputs_sha256"]
        assert meta["fit"]["n_params"] > 0 and meta["fit"]["train_s"] >= 0
        assert meta["predict_latency_us_per_query"] >= 0
        assert meta["torch_version"] and meta["numpy_version"]
        split = json.loads((root / run / "split.json").read_text())
        parts = [set(split[p]) for p in ("train", "val", "test")]
        assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
        z = np.load(root / run / "preds.npz")
        for part in ("val", "test"):
            assert {f"{part}_design_id", f"{part}_run_id", f"{part}_X", f"{part}_y"} <= set(z)
            n = len(z[f"{part}_y"])
            assert z[f"{part}_X"].shape == (n, 5)
            if run.startswith("A"):
                assert z[f"{part}_mean"].shape == z[f"{part}_var"].shape
                assert z[f"{part}_mean"].shape[0] == n and z[f"{part}_mean"].shape[2] == 2
                assert (z[f"{part}_var"] > 0).all()
            else:
                assert z[f"{part}_probs"].shape == (n, 11)
                np.testing.assert_allclose(z[f"{part}_probs"].sum(axis=1), 1.0, rtol=1e-6)

    capsys.readouterr()
    assert train.main([str(config), "--out", str(out)]) == 0
    assert capsys.readouterr().out.count("existing meta.json") == len(expected)


def test_unknown_model_in_config_is_rejected(tmp_path):
    config = tmp_path / "train.yaml"
    write_config(config)
    config.write_text(
        config.read_text().replace("models: [m0, m2, m5, m3]", "models: [m0, nope]"), encoding="utf-8"
    )
    with pytest.raises(SchemaError, match="unknown model"):
        train.TrainConfig.load(config)

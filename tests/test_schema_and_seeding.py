"""The Unity <-> Python contract on real harness output, and seed determinism (WP3.4)."""

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from bowling_uq import data
from bowling_uq.schema import RunInput, RunOutput, SchemaError, iter_jsonl, read_jsonl, to_dict
from bowling_uq.seeding import rng_for, seed_everything

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


def test_unity_sample_outputs_parse_strictly():
    rows = read_jsonl(SAMPLE / "outputs.jsonl", RunOutput)
    assert rows and all(r.error is None for r in rows)
    raw = next(iter_jsonl(SAMPLE / "outputs.jsonl"))
    assert set(raw) == set(to_dict(rows[0])), "every C# output field has a Python counterpart"


def test_unity_sample_dataset_loads_and_joins():
    df = data.load_dataset(SAMPLE)
    s = data.summary(df)
    assert s["runs"] == len(read_jsonl(SAMPLE / "inputs.jsonl", RunInput))
    assert s["errors"] == 0 and s["timeouts"] == 0
    assert df.attrs["manifest"]["counts"]["outputs"] == s["runs"]
    assert df.attrs["settings"]["schema"] == "bowling-uq.sim_settings.v1"


def test_output_rows_are_checked():
    good = next(iter_jsonl(SAMPLE / "outputs.jsonl"))
    for change in (
        {"pins_down": 11},
        {"exit_reason": "pit"},
        {"pin_mask": good["pin_mask"] ^ 1},
        {"strike": 1},
    ):
        with pytest.raises(SchemaError):
            RunOutput.from_dict({**good, **change})
    with pytest.raises(SchemaError):
        RunOutput.from_dict({k: v for k, v in good.items() if k != "wall_ms"})
    with pytest.raises(SchemaError):
        RunOutput.from_dict({**good, "new_field": 1})


def test_input_rows_are_checked():
    good = json.loads((SAMPLE / "inputs.jsonl").read_text().splitlines()[0])
    assert RunInput.from_dict(good).release.v == good["release"]["v"]
    bad_cases = [
        {**good, "releese": good["release"]},
        {**good, "release": {**good["release"], "spin": 1.0}},
        {**good, "release": {**good["release"], "v": -1.0}},
        {**good, "deck": {"dx": [0.0] * 9, "dz": None, "mass": None}},
        {**good, "run_id": "7"},
    ]
    for bad in bad_cases:
        with pytest.raises(SchemaError):
            RunInput.from_dict(bad)


def test_seed_everything_repeats_python_numpy_and_torch():
    def draw():
        g = seed_everything(123)
        return random.random(), np.random.rand(), torch.rand(3).tolist(), g.random()  # noqa: NPY002

    assert draw() == draw()
    seed_everything(124)
    assert torch.rand(1).item() != (seed_everything(123), torch.rand(1).item())[1]


def test_rng_for_is_keyed_not_ordered():
    a = rng_for(5, 1, 7, 2).random(3)
    _ = rng_for(5, 1, 7, 1).random(100)
    assert np.array_equal(a, rng_for(5, 1, 7, 2).random(3))
    assert not np.array_equal(a, rng_for(5, 1, 2, 7).random(3))

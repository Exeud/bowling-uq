"""Row types for the Unity <-> Python data contract (technical plan §3.3).

Mirrors the C# classes in ``unity/Sim`` (``RunInput.cs``, ``RunOutput.cs``): same snake_case field
names, SI units, and the same strictness. Unknown or missing keys are errors on both sides, so
schema drift fails loudly instead of silently dropping data.

Conventions:
    * lane frame: +z down-lane from the release line, +x to the bowler's right, +y up;
    * ``theta`` in rad (+ aims towards +x), ``omega_z`` in rad/s (+ hooks towards -x);
    * deck arrays are indexed by pin number - 1 (standard 1-10 numbering);
    * ``pin_mask`` bit (n - 1) is set when pin n is down.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints

RELEASE_KEYS = ("v", "x0", "h0", "theta", "omega_z")
N_PINS = 10
EXIT_REASONS = ("side", "end", "fell", "none")


class SchemaError(ValueError):
    """A row does not match the contract."""


def _from_dict[T](cls: type[T], data: dict[str, Any], where: str) -> T:
    if not isinstance(data, dict):
        raise SchemaError(f"{where}: expected an object, got {type(data).__name__}")
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    missing = {f.name for f in dataclasses.fields(cls) if f.name not in data and _required(f)}
    if unknown:
        raise SchemaError(f"{where}: unknown field(s) {sorted(unknown)}")
    if missing:
        raise SchemaError(f"{where}: missing field(s) {sorted(missing)}")
    hints = get_type_hints(cls)
    kwargs = {}
    for name, value in data.items():
        nested = _NESTED.get((cls, name))
        kwargs[name] = _from_dict(nested, value, f"{where}.{name}") if nested and value is not None else value
        _check_type(hints[name], kwargs[name], f"{where}.{name}")
    return cls(**kwargs)


def _required(f: dataclasses.Field) -> bool:
    return f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING


def _check_type(hint: Any, value: Any, where: str) -> None:
    allowed = get_args(hint) if get_origin(hint) in (Union, UnionType) else (hint,)
    if value is None:
        if type(None) not in allowed:
            raise SchemaError(f"{where}: null not allowed")
        return
    base = next(a for a in allowed if a is not type(None))
    ok = {
        float: isinstance(value, int | float) and not isinstance(value, bool),
        int: isinstance(value, int) and not isinstance(value, bool),
        bool: isinstance(value, bool),
        str: isinstance(value, str),
    }.get(base, True)
    if not ok:
        raise SchemaError(f"{where}: expected {base.__name__}, got {value!r}")


@dataclass(frozen=True)
class Release:
    """Post-release ball state in the lane frame (plan §2.6)."""

    v: float
    x0: float
    h0: float
    theta: float
    omega_z: float

    def as_array(self) -> list[float]:
        return [self.v, self.x0, self.h0, self.theta, self.omega_z]


@dataclass(frozen=True)
class Deck:
    """Per-pin perturbations; ``None`` means zeros (offsets) or the default mass."""

    dx: list[float] | None = None
    dz: list[float] | None = None
    mass: list[float] | None = None

    def validate(self, where: str = "deck") -> None:
        for name in ("dx", "dz", "mass"):
            values = getattr(self, name)
            if values is not None and len(values) != N_PINS:
                raise SchemaError(f"{where}.{name}: expected {N_PINS} values, got {len(values)}")
        if self.mass is not None and any(m <= 0 for m in self.mass):
            raise SchemaError(f"{where}.mass: masses must be positive")


@dataclass(frozen=True)
class Lane:
    mu_oil_scale: float = 1.0


@dataclass(frozen=True)
class RunInput:
    """One row of ``inputs.jsonl``: the realised release plus the realised perturbations."""

    run_id: int
    design_id: int
    repeat_idx: int
    release: Release
    nominal: Release | None = None
    deck: Deck | None = None
    lane: Lane | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunInput:
        row = _from_dict(cls, data, f"input {data.get('run_id', '?')}")
        row.validate()
        return row

    def validate(self) -> None:
        r = self.release
        if r.v <= 0:
            raise SchemaError(f"input {self.run_id}: v must be positive")
        if r.h0 < 0:
            raise SchemaError(f"input {self.run_id}: h0 must be >= 0")
        if self.deck is not None:
            self.deck.validate(f"input {self.run_id}.deck")
        if self.lane is not None and self.lane.mu_oil_scale < 0:
            raise SchemaError(f"input {self.run_id}: mu_oil_scale must be >= 0")


@dataclass(frozen=True)
class RunOutput:
    """One row of ``outputs.jsonl`` (plan §2.6). Lane-frame SI values; ``None`` = not observed."""

    run_id: int
    error: str | None
    landing_z: float | None
    landing_vy_in: float | None
    landing_vy_out: float | None
    hop_max: float | None
    rebounds: int
    entry_x: float | None
    entry_angle: float | None
    entry_extrapolated: bool
    first_pin_contact_z: float | None
    skid_end_z: float | None
    breakpoint_z: float | None
    breakpoint_x: float | None
    oil_exit_slip: float | None
    pins_down: int
    pin_mask: int
    strike: bool
    gutter: bool
    exit_reason: str
    exit_z: float | None
    exit_x: float | None
    pins_down_tilt: int
    counter_disagree: bool
    t_settle: float
    timeout: bool
    awake_mask: int
    steps: int
    state_hash: str | None
    wall_ms: float

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunOutput:
        row = _from_dict(cls, data, f"output {data.get('run_id', '?')}")
        if row.exit_reason not in EXIT_REASONS:
            raise SchemaError(f"output {row.run_id}: exit_reason {row.exit_reason!r}")
        if not 0 <= row.pins_down <= N_PINS:
            raise SchemaError(f"output {row.run_id}: pins_down {row.pins_down}")
        if bin(row.pin_mask).count("1") != row.pins_down:
            raise SchemaError(f"output {row.run_id}: pin_mask does not match pins_down")
        return row


_NESTED: dict[tuple[type, str], type] = {
    (RunInput, "release"): Release,
    (RunInput, "nominal"): Release,
    (RunInput, "deck"): Deck,
    (RunInput, "lane"): Lane,
}


def to_dict(row: Any) -> dict[str, Any]:
    """Dataclass -> plain dict (nested), keeping ``None`` values (the C# side expects every key)."""
    return dataclasses.asdict(row)


def read_jsonl[T](path: str | Path, cls: type[T]) -> list[T]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(cls.from_dict(json.loads(line)))  # type: ignore[attr-defined]
            except (SchemaError, json.JSONDecodeError) as e:
                raise SchemaError(f"{path}:{line_no}: {e}") from e
    return rows


def write_jsonl(path: str | Path, rows: Iterable[Any]) -> int:
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(
                json.dumps(to_dict(row) if dataclasses.is_dataclass(row) else row, allow_nan=False) + "\n"
            )
            n += 1
    return n


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def check_override_keys(defaults: dict[str, Any], overrides: dict[str, Any], where: str = "sim") -> None:
    """Every override key must exist in the defaults, recursively (the C# reader is strict)."""
    for key, value in overrides.items():
        if key not in defaults:
            raise SchemaError(f"{where}.{key}: not a sim_settings field")
        if isinstance(value, dict):
            if not isinstance(defaults[key], dict):
                raise SchemaError(f"{where}.{key}: not a section")
            check_override_keys(defaults[key], value, f"{where}.{key}")

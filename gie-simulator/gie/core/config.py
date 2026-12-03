"""Experiment settings and validation. No simulation is performed on import."""
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import re
import tomllib

import numpy as np

from .theory import Physics, build_modes

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/three_points.toml"


@dataclass(frozen=True)
class Case:
    name: str
    power_W: float
    angle: str
    times_s: tuple[float, ...]
    theta_rad: float | None = None
    theta_offset_rad: float = 0.
    trials: int = 100
    workers: int = 4
    dt: float = .1
    burn_in_s: float = 1e5
    backend: str = "c"
    overlap: float = .5
    min_segments: int = 2
    welch_base_nperseg: int = 4194304
    welch_max_nperseg: tuple[int, ...] = (4194304,)

    def modes(self, physics):
        return build_modes(physics, self.power_W, self.angle, self.theta_rad, self.theta_offset_rad)

    def samples(self, time_s):
        return int(round(time_s/self.dt))

    def validate(self, physics):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", self.name):
            raise ValueError(f"Invalid case name: {self.name!r}")
        for key in ("trials", "workers", "min_segments", "welch_base_nperseg"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{self.name}: {key} must be a positive integer")
        if self.backend not in ("c", "python"):
            raise ValueError("backend must be c or python")
        if not np.isfinite(self.dt) or self.dt <= 0 or not np.isfinite(self.burn_in_s) or self.burn_in_s < 0:
            raise ValueError("Require dt > 0 and burn_in_s >= 0")
        if not np.isfinite(self.overlap) or not 0 <= self.overlap < 1:
            raise ValueError("overlap must be in [0, 1)")
        if not self.times_s or tuple(sorted(set(self.times_s))) != self.times_s:
            raise ValueError(f"{self.name}: times_s must be nonempty, increasing, and unique")
        for t in (*self.times_s, self.burn_in_s):
            if not np.isfinite(t) or t < 0 or not np.isclose(t/self.dt, round(t/self.dt), rtol=0., atol=1e-6):
                raise ValueError(f"{self.name}: all times must be finite integer multiples of dt")
        if self.times_s[0] <= self.burn_in_s:
            raise ValueError("Every time must be greater than burn_in_s")
        if self.angle not in ("phase", "optimal", "fixed"):
            raise ValueError("angle must be phase, optimal, or fixed")
        if self.angle == "fixed":
            if self.theta_rad is None or self.theta_offset_rad != 0:
                raise ValueError("fixed requires theta_rad and no theta_offset_rad")
        elif self.theta_rad is not None or (self.angle == "phase" and self.theta_offset_rad != 0):
            raise ValueError("theta_rad is only for fixed; offsets are only for optimal")
        if not np.isfinite(self.theta_offset_rad):
            raise ValueError("theta_offset_rad must be finite")
        if not self.welch_max_nperseg or len(set(self.welch_max_nperseg)) != len(self.welch_max_nperseg):
            raise ValueError("welch_max_nperseg must be a nonempty list of unique powers of two")
        for n in (self.welch_base_nperseg, *self.welch_max_nperseg):
            if type(n) is not int or n < 16 or n & (n-1):
                raise ValueError("Welch sizes must be powers of two >= 16")
        if min(self.welch_max_nperseg) < self.welch_base_nperseg:
            raise ValueError("Welch maximum must be >= base size")
        self.modes(physics)
        for time in self.times_s:
            for maximum in self.welch_max_nperseg:
                choose_nperseg(self.samples(time)-self.samples(self.burn_in_s), self, maximum)


@dataclass(frozen=True)
class Experiment:
    physics: Physics
    cases: tuple[Case, ...]
    seed: int | None
    paired_noise: bool
    output_root: Path
    config_path: Path


def load(path=None, names=None, workers=None, trials=None, *, seed=None, paired_noise=None, settings=None):
    if path is None:
        settings_file = ROOT / "settings.toml"
        path = settings_file if settings_file.is_file() else DEFAULT_CONFIG
    path = Path(path).resolve()
    if settings is None:
        with path.open("rb") as f:
            settings = tomllib.load(f)
    if set(settings)-{"output_root", "seed", "paired_noise", "defaults", "physics", "cases"}:
        raise ValueError("Unknown top-level config keys")
    physics = Physics(**settings.get("physics", {}))
    physics.validate()
    defaults = settings.get("defaults", {})
    allowed = set(Case.__dataclass_fields__)-{"name", "power_W", "angle", "theta_rad", "theta_offset_rad"}
    if set(defaults)-allowed:
        raise ValueError(f"Unknown defaults: {set(defaults)-allowed}")
    cases = []
    for item in settings.get("cases", []):
        values = defaults | item
        for key in ("times_s", "welch_max_nperseg"):
            if key in values:
                values[key] = tuple(values[key])
        case = Case(**values)
        if workers is not None:
            case = replace(case, workers=workers)
        if trials is not None:
            case = replace(case, trials=trials)
        case.validate(physics)
        cases.append(case)
    if not cases or len({c.name for c in cases}) != len(cases):
        raise ValueError("Need at least one case, with unique names")
    if names:
        unknown = set(names)-{c.name for c in cases}
        if unknown:
            raise ValueError(f"Unknown --case names: {unknown}")
        cases = [c for c in cases if c.name in names]
    configured_seed = settings.get("seed")
    if seed is None:
        seed = configured_seed
    if paired_noise is None:
        # Older TOML files with an explicit seed used matched noise across cases.
        paired_noise = settings.get("paired_noise", configured_seed is not None)
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError("seed must be a nonnegative integer")
    if type(paired_noise) is not bool:
        raise ValueError("paired_noise must be boolean")
    output = Path(settings.get("output_root", "gie/results")).expanduser()
    # Always relative to the project root, independent of current directory.
    if not output.is_absolute():
        output = ROOT/output
    return Experiment(physics, tuple(cases), seed, paired_noise, output.resolve(), path)


def segment_count(samples, size, overlap):
    step = int(size*(1-overlap))
    if step <= 0:
        raise ValueError("overlap leaves zero step")
    return 0 if samples < size else 1+(samples-size)//step


def choose_nperseg(samples, case, maximum):
    candidate = case.welch_base_nperseg
    while candidate >= 16 and segment_count(samples, candidate, case.overlap) < case.min_segments:
        candidate //= 2
    if candidate < 16:
        raise ValueError(f"{case.name}: too few tail samples for Welch")
    while (2*candidate <= maximum and
           segment_count(samples, 2*candidate, case.overlap) >= case.min_segments):
        candidate *= 2
    return candidate


def fingerprint(experiment, case, source_hash):
    settings = asdict(case)
    # Core count and trial count may change on resume; physics may not.
    settings.pop("workers")
    settings.pop("trials")
    payload = dict(case=settings, physics=asdict(experiment.physics), seed=experiment.seed,
                   paired_noise=experiment.paired_noise, source_hash=source_hash)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

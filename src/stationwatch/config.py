"""Settings. One frozen Config, checked when it is built.

Order of precedence, weakest first:
defaults in the code < YAML file < STATIONWATCH_* environment variables < overrides.
"""

import os
from dataclasses import dataclass, fields

import yaml

ENV_PREFIX = "STATIONWATCH_"
MODEL_TYPES = ("logreg", "forest")


class ConfigError(ValueError):
    """A setting is misspelled or has a bad value."""


@dataclass(frozen=True)
class Config:
    seed: int = 42
    model_type: str = "logreg"
    logreg_c: float = 1.0
    forest_trees: int = 100
    forest_max_depth: int = 6
    threshold: float = 0.5
    runs_dir: str = "runs"
    registry_dir: str = "registry"
    reports_dir: str = "reports"

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            want = type(f.default)
            if want is float and isinstance(value, int) and not isinstance(value, bool):
                value = float(value)
                object.__setattr__(self, f.name, value)
            if isinstance(value, bool) or not isinstance(value, want):
                raise ConfigError(
                    f"Setting '{f.name}' must be {want.__name__}, got {value!r}."
                )
        if self.seed < 0:
            raise ConfigError(f"Setting 'seed' must be 0 or more, got {self.seed}.")
        if self.model_type not in MODEL_TYPES:
            raise ConfigError(
                f"Setting 'model_type' must be one of {MODEL_TYPES}, "
                f"got {self.model_type!r}."
            )
        if self.logreg_c <= 0:
            raise ConfigError(
                f"Setting 'logreg_c' must be above 0, got {self.logreg_c}."
            )
        if self.forest_trees < 1:
            raise ConfigError(
                f"Setting 'forest_trees' must be 1 or more, got {self.forest_trees}."
            )
        if self.forest_max_depth < 1:
            raise ConfigError(
                "Setting 'forest_max_depth' must be 1 or more, "
                f"got {self.forest_max_depth}."
            )
        if not 0 < self.threshold < 1:
            raise ConfigError(
                f"Setting 'threshold' must be between 0 and 1, got {self.threshold}."
            )


def _check_names(names, known, where):
    unknown = sorted(set(names) - known)
    if unknown:
        raise ConfigError(
            f"Unknown setting(s) {unknown} in {where}. Valid settings: {sorted(known)}."
        )


def _coerce(name, raw):
    want = type(getattr(Config(), name))
    try:
        return want(raw)
    except ValueError:
        raise ConfigError(
            f"Environment variable {ENV_PREFIX}{name.upper()} must be "
            f"{want.__name__}, got {raw!r}."
        ) from None


def load_config(path=None, env=None, overrides=None):
    """Build a Config from defaults, a YAML file, environment and overrides."""
    env = os.environ if env is None else env
    known = {f.name for f in fields(Config)}
    values = {}

    if path is not None:
        with open(path, encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        if not isinstance(data, dict):
            raise ConfigError(f"The file {path} must hold 'name: value' lines.")
        _check_names(data, known, f"file {path}")
        values.update(data)

    for key, raw in env.items():
        if key.startswith(ENV_PREFIX):
            name = key[len(ENV_PREFIX) :].lower()
            _check_names([name], known, f"environment variable {key}")
            values[name] = _coerce(name, raw)

    if overrides:
        given = {k: v for k, v in overrides.items() if v is not None}
        _check_names(given, known, "the overrides")
        values.update(given)

    return Config(**values)

"""Path resolution and configuration loading.

The project directory may live in a cloud-synced folder, so large data and
intermediate files are kept elsewhere.  Resolution order for each location:
environment variable, then ``config/local.toml`` (machine-specific, optional),
then a default inside the project directory.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path


def project_root() -> Path:
    """Directory that contains ``pyproject.toml`` (two levels above this package)."""
    return Path(__file__).resolve().parents[2]


def load_toml(path: str | Path) -> dict:
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def _local_paths() -> dict:
    local = project_root() / "config" / "local.toml"
    return load_toml(local).get("paths", {}) if local.is_file() else {}


def _resolve(env_var: str, key: str, default: Path) -> Path:
    value = os.environ.get(env_var) or _local_paths().get(key)
    return Path(value).expanduser() if value else default


def data_dir() -> Path:
    """Where the downloaded connectome files live (``FLYGWT_DATA_DIR`` / ``paths.data_dir`` / ``<project>/data``)."""
    return _resolve("FLYGWT_DATA_DIR", "data_dir", project_root() / "data")


def work_dir() -> Path:
    """Where large intermediate files (null ensembles, caches) go (``FLYGWT_WORK_DIR`` / ``paths.work_dir`` / ``<project>/work``)."""
    return _resolve("FLYGWT_WORK_DIR", "work_dir", project_root() / "work")


def results_dir() -> Path:
    """Where result tables and figures go (``FLYGWT_RESULTS_DIR`` / ``paths.results_dir`` / ``<project>/results``)."""
    return _resolve("FLYGWT_RESULTS_DIR", "results_dir", project_root() / "results")

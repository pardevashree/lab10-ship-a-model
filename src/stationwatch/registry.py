"""Versioned model storage: registry/v0001, v0002, ... Never overwrites."""

import hashlib
import json
import re
from pathlib import Path

import joblib

from stationwatch.card import render_card

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"
CARD_FILE = "MODEL_CARD.md"


class RegistryError(Exception):
    """Base class for registry problems with a clear message."""


class ModelNotFoundError(RegistryError):
    pass


class IntegrityError(RegistryError):
    pass


def sha256_of(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def list_versions(root):
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(
        p.name for p in root.iterdir() if p.is_dir() and re.fullmatch(r"v\d{4}", p.name)
    )


def save_version(root, model, meta):
    """Save into the next free folder. Returns the version name."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    existing = list_versions(root)
    number = int(existing[-1][1:]) + 1 if existing else 1
    while True:
        name = f"v{number:04d}"
        try:
            (root / name).mkdir()  # fails if it exists, so nothing is overwritten
            break
        except FileExistsError:
            number += 1
    folder = root / name
    joblib.dump(model, folder / MODEL_FILE)
    meta = dict(meta)
    meta["version"] = name
    meta["model_sha256"] = sha256_of(folder / MODEL_FILE)
    text = json.dumps(meta, indent=2, sort_keys=True) + "\n"
    (folder / METADATA_FILE).write_text(text, encoding="utf-8")
    (folder / CARD_FILE).write_text(render_card(meta), encoding="utf-8")
    return name


def find_matching_version(root, meta):
    """A saved version with the same settings, data and test scores, if any."""
    for name in list_versions(root):
        text = (Path(root) / name / METADATA_FILE).read_text(encoding="utf-8")
        saved = json.loads(text)
        if (
            saved["settings"] == meta["settings"]
            and saved["data_fingerprint"] == meta["data_fingerprint"]
            and saved["metrics"]["test"] == meta["metrics"]["test"]
        ):
            return name
    return None


def resolve_version(root, version):
    versions = list_versions(root)
    if version == "latest":
        if not versions:
            raise ModelNotFoundError(f"No versions found in '{root}'.")
        return versions[-1]
    if version not in versions:
        available = ", ".join(versions) or "none"
        raise ModelNotFoundError(
            f"Version '{version}' was not found in '{root}'. "
            f"Available versions: {available}."
        )
    return version


def load_version(root, version="latest"):
    """Load a model by name or 'latest'. Refuses a file whose hash is wrong.

    Only load files that this project saved. A joblib file is a pickle, and
    loading a pickle from someone else can run their code.
    """
    name = resolve_version(root, version)
    folder = Path(root) / name
    model_path = folder / MODEL_FILE
    meta_path = folder / METADATA_FILE
    if not model_path.exists() or not meta_path.exists():
        raise ModelNotFoundError(f"Version '{name}' is missing its model or metadata.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if sha256_of(model_path) != meta.get("model_sha256"):
        raise IntegrityError(
            f"The model file of {name} does not match its saved hash. "
            "Refusing to load it."
        )
    return joblib.load(model_path), meta

"""Run log: one JSON line per run, written as the run happens."""

import json
import subprocess
import time
from pathlib import Path

import pandas as pd


def code_version():
    """The Git commit of the code, or 'unknown'."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    text = out.stdout.strip()
    return text if out.returncode == 0 and text else "unknown"


def read_runs(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def log_run(path, record):
    """Add one run to the log and return the saved record."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = {"run_id": len(read_runs(path)) + 1, **record}
    saved["logged_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(saved, sort_keys=True) + "\n")
    return saved


def best_run(runs, metric="f1"):
    """The run with the highest validation metric. A tie keeps the earlier run."""
    if not runs:
        raise ValueError("The run log is empty.")
    best = runs[0]
    for run in runs[1:]:
        if run["validation"][metric] > best["validation"][metric]:
            best = run
    return best


def runs_to_table(runs):
    """One flat row per run, for reports/results.csv."""
    rows = []
    for run in runs:
        settings = {k: v for k, v in run["settings"].items() if k != "model_type"}
        row = {"run_id": run["run_id"], "name": run["name"]}
        row["model_type"] = run["model_type"]
        row.update(settings)
        row.update({f"val_{k}": v for k, v in run["validation"].items()})
        row["data_fingerprint"] = run["data_fingerprint"]
        row["code_version"] = run["code_version"]
        rows.append(row)
    return pd.DataFrame(rows)

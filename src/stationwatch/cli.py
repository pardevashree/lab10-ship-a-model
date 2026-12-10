"""Commands. Run from the repository root, for example:
python -m stationwatch.cli --config configs/base.yaml sweep
"""

import argparse
import json
import os
import sys
from dataclasses import asdict, fields
from pathlib import Path

from stationwatch.config import Config, ConfigError, load_config
from stationwatch.data import fingerprint, load_table, split_data
from stationwatch.registry import (
    RegistryError,
    find_matching_version,
    load_version,
    save_version,
)
from stationwatch.serve import InputError, failure_message, predict_chance, startup_line
from stationwatch.tracking import best_run, read_runs, runs_to_table
from stationwatch.train import (
    CHOSEN_METRIC,
    baseline_scores,
    build_metadata,
    candidate_configs,
    evaluate,
    fit_model,
    repeat_over_seeds,
    run_baseline,
    run_one,
)

EXAMPLE_STATION = {
    "hour": 8,
    "weekday": 1,
    "temp_c": 12,
    "rain_mm": 0,
    "capacity": 20,
    "bikes_now": 3,
    "event_nearby": 0,
    "minutes_since_restock": 240,
}


def prepare(cfg):
    """Load the table and split it once. The seed comes from the Config."""
    train, validation, test = split_data(load_table(), cfg.seed)
    sizes = {
        "train": len(train),
        "validation": len(validation),
        "test": len(test),
        "train_positive_rate": round(float(train["runs_empty"].mean()), 4),
    }
    return train, validation, test, fingerprint(train), sizes


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")


def cmd_sweep(cfg):
    """Baseline plus nine runs. Uses train and validation rows only."""
    train, validation, _, fp, _ = prepare(cfg)
    log_path = Path(cfg.runs_dir) / "runs.jsonl"
    if log_path.exists():
        log_path.unlink()  # a sweep always starts a fresh log
    run_baseline(cfg, train, validation, fp, log_path)
    for name, run_cfg in candidate_configs(cfg):
        run_one(run_cfg, train, validation, fp, log_path, name)

    runs = read_runs(log_path)
    reports = Path(cfg.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    runs_to_table(runs).to_csv(reports / "results.csv", index=False)

    models = [r for r in runs if r["model_type"] != "baseline"]
    best = best_run(models, CHOSEN_METRIC)
    best_cfg = Config(**best["settings"])
    seeds = repeat_over_seeds(
        best_cfg, train, validation, [cfg.seed + i for i in range(3)]
    )
    margin = max(seeds["range"], 0.01)
    top = best["validation"][CHOSEN_METRIC]
    tied = [r["name"] for r in models if r["validation"][CHOSEN_METRIC] >= top - margin]
    write_json(
        reports / "choice.json",
        {
            "chosen_name": best["name"],
            "chosen_settings": best["settings"],
            "metric": CHOSEN_METRIC,
            "validation": best["validation"],
            "validation_seeds": seeds,
            "tie_margin": margin,
            "effectively_tied": tied,
            "data_fingerprint": fp,
        },
    )
    print(f"Chosen on validation {CHOSEN_METRIC}: {best['name']} ({top})")
    print(f"Seeds: mean {seeds['mean']}, range {seeds['min']} to {seeds['max']}")
    print(f"Effectively tied (within {margin}): {', '.join(tied)}")
    return 0


def cmd_save(cfg):
    """Save a model as a new version. Validation scores only, test not scored."""
    train, validation, _, fp, sizes = prepare(cfg)
    model = fit_model(cfg, train)
    meta = build_metadata(
        cfg,
        fp,
        sizes,
        evaluate(model, cfg.threshold, validation),
        baseline_scores(train["runs_empty"], validation),
        name=f"{cfg.model_type} candidate",
    )
    version = save_version(cfg.registry_dir, model, meta)
    print(f"Saved {version} (test rows not scored)")
    return 0


def cmd_final(cfg):
    """Score the test rows once, for the chosen model only, and save a version."""
    reports = Path(cfg.reports_dir)
    choice_file = reports / "choice.json"
    if not choice_file.exists():
        raise ConfigError(f"{choice_file} not found. Run the sweep first.")
    choice = json.loads(choice_file.read_text(encoding="utf-8"))
    chosen = Config(**choice["chosen_settings"])
    train, validation, test, fp, sizes = prepare(chosen)
    if fp != choice["data_fingerprint"]:
        raise ConfigError("The training rows changed since the sweep. Run it again.")
    model = fit_model(chosen, train)
    val = evaluate(model, chosen.threshold, validation)
    base_val = baseline_scores(train["runs_empty"], validation)
    test_scores = evaluate(model, chosen.threshold, test)
    base_test = baseline_scores(train["runs_empty"], test)
    meta = build_metadata(
        chosen,
        fp,
        sizes,
        val,
        base_val,
        name=choice["chosen_name"],
        seeds=choice["validation_seeds"],
        test=test_scores,
        baseline_test=base_test,
    )
    version = find_matching_version(cfg.registry_dir, meta)
    if version is None:
        version = save_version(cfg.registry_dir, model, meta)
    write_json(
        reports / "final.json",
        {
            "version": version,
            "chosen_name": choice["chosen_name"],
            "settings": asdict(chosen),
            "validation": val,
            "validation_seeds": choice["validation_seeds"],
            "test": test_scores,
            "baseline_test": base_test,
            "data_fingerprint": fp,
        },
    )
    print(f"Final model is {version}. Test scores: {test_scores}")
    return 0


def cmd_app_check(cfg):
    """Write reports/app_check.txt using the same code the app uses."""
    root = os.environ.get("MODEL_ROOT", cfg.registry_dir)
    version = os.environ.get("MODEL_VERSION", "latest")
    model, meta = load_version(root, version)
    chance = predict_chance(model, EXAMPLE_STATION)
    try:
        predict_chance(model, dict(EXAMPLE_STATION, hour=99))
        out_of_range = "(no error: this should not happen)"
    except InputError as error:
        out_of_range = str(error)
    try:
        load_version(root, "v9999")
        missing = "(no error: this should not happen)"
    except RegistryError as error:
        missing = failure_message(error)
    text = "\n".join(
        [
            "1. Line printed when the app starts:",
            startup_line(meta, root),
            "",
            "2. One prediction. Inputs used:",
            json.dumps(EXAMPLE_STATION),
            f"Chance of running empty: {chance:.0%}",
            "",
            "3. Out-of-range input (hour = 99):",
            out_of_range,
            "",
            "4. App started with MODEL_VERSION=v9999:",
            missing,
            "",
        ]
    )
    path = Path(cfg.reports_dir) / "app_check.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(text)
    return 0


COMMANDS = {
    "sweep": cmd_sweep,
    "save": cmd_save,
    "final": cmd_final,
    "app-check": cmd_app_check,
}


def build_parser():
    parser = argparse.ArgumentParser(prog="stationwatch")
    parser.add_argument("--config", default=None, help="path to a YAML file")
    for f in fields(Config):
        parser.add_argument(
            "--" + f.name.replace("_", "-"),
            dest=f.name,
            type=type(f.default),
            default=None,
        )
    parser.add_argument("command", choices=sorted(COMMANDS))
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    overrides = {f.name: getattr(args, f.name) for f in fields(Config)}
    try:
        cfg = load_config(args.config, overrides=overrides)
        return COMMANDS[args.command](cfg)
    except (ConfigError, RegistryError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

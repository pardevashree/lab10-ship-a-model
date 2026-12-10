"""Training: models, scores, the baseline, one logged run."""

import platform
import time
from dataclasses import asdict, replace
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stationwatch.data import FEATURES, LABEL
from stationwatch.tracking import code_version, log_run

CHOSEN_METRIC = "f1"
LIBRARIES = ("numpy", "pandas", "scikit-learn", "joblib", "PyYAML", "gradio")


def build_model(cfg):
    if cfg.model_type == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=cfg.logreg_c, max_iter=1000, random_state=cfg.seed),
        )
    return RandomForestClassifier(
        n_estimators=cfg.forest_trees,
        max_depth=cfg.forest_max_depth,
        random_state=cfg.seed,
        n_jobs=1,
    )


def fit_model(cfg, train):
    model = build_model(cfg)
    model.fit(train[FEATURES], train[LABEL])
    return model


def score_predictions(y_true, y_pred):
    """Scores for the label 1 (station runs empty), plus the counts behind them."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    n = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": n,
        "positives": tp + fn,
        "accuracy": round((tp + tn) / n, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "missed": fn,
        "false_alarms": fp,
    }


def evaluate(model, threshold, df):
    chance = model.predict_proba(df[FEATURES])[:, 1]
    return score_predictions(df[LABEL], (chance >= threshold).astype(int))


def baseline_scores(y_train, df):
    """The most-common-label baseline, scored on the rows in df."""
    majority = int(np.mean(y_train) >= 0.5)
    return score_predictions(df[LABEL], np.full(len(df), majority))


def run_one(cfg, train, validation, fingerprint, log_path, name):
    """Fit one model, score it on the validation rows, write the run down."""
    model = fit_model(cfg, train)
    record = log_run(
        log_path,
        {
            "name": name,
            "model_type": cfg.model_type,
            "settings": asdict(cfg),
            "data_fingerprint": fingerprint,
            "code_version": code_version(),
            "validation": evaluate(model, cfg.threshold, validation),
        },
    )
    return model, record


def run_baseline(cfg, train, validation, fingerprint, log_path):
    return log_run(
        log_path,
        {
            "name": "baseline",
            "model_type": "baseline",
            "settings": asdict(cfg),
            "data_fingerprint": fingerprint,
            "code_version": code_version(),
            "validation": baseline_scores(train[LABEL], validation),
        },
    )


def candidate_configs(base):
    """The sweep: nine runs of two kinds of model."""
    runs = []
    for c in (0.1, 1.0, 10.0):
        cfg = replace(base, model_type="logreg", logreg_c=c)
        runs.append((f"logreg_c{c}", cfg))
    cfg = replace(base, model_type="logreg", threshold=0.3)
    runs.append(("logreg_c1.0_thr0.3", cfg))
    for depth in (3, 6, 10):
        cfg = replace(base, model_type="forest", forest_max_depth=depth)
        runs.append((f"forest_d{depth}", cfg))
    cfg = replace(base, model_type="forest", forest_max_depth=6, forest_trees=200)
    runs.append(("forest_d6_t200", cfg))
    cfg = replace(base, model_type="forest", threshold=0.3)
    runs.append(("forest_d6_thr0.3", cfg))
    return runs


def repeat_over_seeds(cfg, train, validation, seeds, metric=CHOSEN_METRIC):
    """Same settings, different model seeds, same split. Mean and range."""
    values = []
    for seed in seeds:
        model = fit_model(replace(cfg, seed=seed), train)
        values.append(evaluate(model, cfg.threshold, validation)[metric])
    return {
        "metric": metric,
        "seeds": list(seeds),
        "values": values,
        "mean": round(float(np.mean(values)), 4),
        "min": min(values),
        "max": max(values),
        "range": round(max(values) - min(values), 4),
    }


def library_versions():
    found = {"python": platform.python_version()}
    for name in LIBRARIES:
        try:
            found[name] = package_version(name)
        except PackageNotFoundError:
            found[name] = "not installed"
    return found


def build_metadata(
    cfg,
    fingerprint,
    sizes,
    validation,
    baseline_validation,
    name="",
    seeds=None,
    test=None,
    baseline_test=None,
):
    """Everything the registry and the model card need to know about a model."""
    return {
        "name": name,
        "settings": asdict(cfg),
        "features": FEATURES,
        "metric_chosen_on": CHOSEN_METRIC,
        "data_fingerprint": fingerprint,
        "split_sizes": sizes,
        "code_version": code_version(),
        "library_versions": library_versions(),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "metrics": {
            "validation": validation,
            "baseline_validation": baseline_validation,
            "validation_seeds": seeds,
            "test": test,
            "baseline_test": baseline_test,
        },
    }

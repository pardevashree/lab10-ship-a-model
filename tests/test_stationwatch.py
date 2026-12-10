"""Tests for stationwatch. Each test runs in a few seconds."""

import pytest

from stationwatch.card import render_card
from stationwatch.config import Config, ConfigError, load_config
from stationwatch.data import LABEL, fingerprint, load_table, split_data
from stationwatch.registry import (
    IntegrityError,
    ModelNotFoundError,
    load_version,
    save_version,
)
from stationwatch.serve import InputError, predict_chance
from stationwatch.tracking import best_run, read_runs
from stationwatch.train import (
    CHOSEN_METRIC,
    baseline_scores,
    build_metadata,
    evaluate,
    fit_model,
    run_one,
)

YAML_TEXT = "seed: 7\nmodel_type: forest\nthreshold: 0.4\n"
SIZES = {
    "train": 3600,
    "validation": 1200,
    "test": 1200,
    "train_positive_rate": 0.25,
}
GOOD_STATION = {
    "hour": 8,
    "weekday": 1,
    "temp_c": 12,
    "rain_mm": 0,
    "capacity": 20,
    "bikes_now": 3,
    "event_nearby": 0,
    "minutes_since_restock": 240,
}


@pytest.fixture(scope="session")
def tables():
    df = load_table()
    train, validation, test = split_data(df, Config().seed)
    return df, train, validation, test, fingerprint(train)


def model_and_meta(cfg, tables, with_test=False):
    _, train, validation, test, fp = tables
    model = fit_model(cfg, train)
    extra = {}
    if with_test:
        extra = {
            "test": evaluate(model, cfg.threshold, test),
            "baseline_test": baseline_scores(train[LABEL], test),
        }
    meta = build_metadata(
        cfg,
        fp,
        SIZES,
        evaluate(model, cfg.threshold, validation),
        baseline_scores(train[LABEL], validation),
        **extra,
    )
    return model, meta


# 1. Configuration precedence: file, then environment, then override.
@pytest.mark.parametrize(
    ("env", "overrides", "seed", "threshold"),
    [
        ({}, {}, 7, 0.4),
        ({"STATIONWATCH_SEED": "11"}, {}, 11, 0.4),
        ({"STATIONWATCH_SEED": "11"}, {"seed": 13}, 13, 0.4),
        ({"STATIONWATCH_THRESHOLD": "0.3"}, {"threshold": None}, 7, 0.3),
    ],
)
def test_precedence(tmp_path, env, overrides, seed, threshold):
    path = tmp_path / "test.yaml"
    path.write_text(YAML_TEXT, encoding="utf-8")
    cfg = load_config(path, env=env, overrides=overrides)
    assert cfg.model_type == "forest"  # the file beats the default
    assert cfg.seed == seed
    assert cfg.threshold == threshold
    assert cfg.forest_trees == Config().forest_trees  # untouched default


def test_defaults_used_when_nothing_is_given():
    assert load_config(None, env={}) == Config()


# 2. Invalid settings and misspelled settings stop with a clear message.
@pytest.mark.parametrize(
    "bad",
    [
        {"seed": -1},
        {"model_type": "svm"},
        {"threshold": 1.5},
        {"logreg_c": 0},
        {"forest_trees": 0},
        {"seed": "x"},
    ],
)
def test_invalid_setting_is_refused(bad):
    with pytest.raises(ConfigError, match=next(iter(bad))):
        Config(**bad)


def test_misspelled_setting_is_refused(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("modle_type: forest\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown setting"):
        load_config(path, env={})
    with pytest.raises(ConfigError, match="Unknown setting"):
        load_config(None, env={"STATIONWATCH_SEDD": "1"})
    with pytest.raises(ConfigError, match="must be int"):
        load_config(None, env={"STATIONWATCH_SEED": "abc"})


# 3. The split has the right sizes and the parts do not overlap.
def test_split_sizes_and_no_overlap(tables):
    df, train, validation, test, _ = tables
    assert df.index.is_unique
    assert len(train) + len(validation) + len(test) == len(df)
    assert abs(len(train) - 0.6 * len(df)) <= 1
    assert abs(len(validation) - 0.2 * len(df)) <= 1
    assert abs(len(test) - 0.2 * len(df)) <= 1
    assert set(train.index).isdisjoint(validation.index)
    assert set(train.index).isdisjoint(test.index)
    assert set(validation.index).isdisjoint(test.index)
    overall = df[LABEL].mean()
    for part in (train, validation, test):
        assert abs(part[LABEL].mean() - overall) < 0.01


# 4. Same configuration gives the same metrics and fingerprint.
def test_same_config_same_metrics_and_fingerprint(tables):
    df, train, validation, _, fp = tables
    cfg = Config(model_type="forest", forest_trees=30)
    first = evaluate(fit_model(cfg, train), cfg.threshold, validation)
    second = evaluate(fit_model(cfg, train), cfg.threshold, validation)
    assert first == second
    assert fingerprint(split_data(df, cfg.seed)[0]) == fp
    assert fingerprint(split_data(df, cfg.seed + 1)[0]) != fp


# 5. The chosen kind of model beats the baseline on the chosen measure.
@pytest.mark.parametrize("model_type", ["logreg", "forest"])
def test_model_beats_baseline(tables, model_type):
    _, train, validation, _, _ = tables
    cfg = Config(model_type=model_type, threshold=0.3)
    model = fit_model(cfg, train)
    model_score = evaluate(model, cfg.threshold, validation)[CHOSEN_METRIC]
    baseline = baseline_scores(train[LABEL], validation)[CHOSEN_METRIC]
    assert model_score > baseline + 0.2


# 6. The run log records a run and can find the best one.
def test_run_log_records_runs_and_finds_best(tmp_path, tables):
    _, train, validation, _, fp = tables
    path = tmp_path / "runs.jsonl"
    for c in (0.0001, 1.0):
        run_one(Config(logreg_c=c), train, validation, fp, path, f"c{c}")
    runs = read_runs(path)
    assert [r["run_id"] for r in runs] == [1, 2]
    assert all(r["data_fingerprint"] == fp for r in runs)
    assert all("code_version" in r and "settings" in r for r in runs)
    scores = [r["validation"][CHOSEN_METRIC] for r in runs]
    assert best_run(runs, CHOSEN_METRIC)["validation"][CHOSEN_METRIC] == max(scores)


# 7. Two saves give two versions and never overwrite.
def test_two_saves_make_two_versions_and_never_overwrite(tmp_path, tables):
    model, meta = model_and_meta(Config(), tables)
    first = save_version(tmp_path, model, meta)
    before = (tmp_path / first / "model.joblib").read_bytes()
    second = save_version(tmp_path, model, meta)
    assert (first, second) == ("v0001", "v0002")
    assert (tmp_path / first / "model.joblib").read_bytes() == before
    _, named = load_version(tmp_path, "v0001")
    _, latest = load_version(tmp_path, "latest")
    assert named["version"] == "v0001"
    assert latest["version"] == "v0002"


def test_missing_version_names_it_and_lists_the_others(tmp_path, tables):
    model, meta = model_and_meta(Config(), tables)
    save_version(tmp_path, model, meta)
    with pytest.raises(ModelNotFoundError, match="v9999") as info:
        load_version(tmp_path, "v9999")
    assert "v0001" in str(info.value)


# 8. A damaged model file is refused.
def test_damaged_model_file_is_refused(tmp_path, tables):
    model, meta = model_and_meta(Config(), tables)
    name = save_version(tmp_path, model, meta)
    path = tmp_path / name / "model.joblib"
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(IntegrityError):
        load_version(tmp_path, name)


# 9. The model card has the required headings and shows the baseline.
def test_card_has_headings_and_baseline(tables):
    _, meta = model_and_meta(Config(), tables, with_test=True)
    meta["version"] = "v0001"
    card = render_card(meta)
    for heading in ("Intended use", "Model", "Data", "Results", "Limits"):
        assert f"\n## {heading}\n" in card
    assert "Baseline (most common label)" in card
    assert "scored once" in card
    assert "missed" in card


def test_card_does_not_claim_test_scores_when_there_are_none(tables):
    _, meta = model_and_meta(Config(), tables, with_test=False)
    card = render_card(meta)
    assert "not scored" in card
    assert "scored once" not in card


# 10. The app gives a probability, and clear errors for bad input.
def test_app_gives_a_probability_for_good_input(tables):
    _, train, _, _, _ = tables
    model = fit_model(Config(), train)
    chance = predict_chance(model, GOOD_STATION)
    assert 0.0 <= chance <= 1.0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"hour": 99}, "'hour' must be between"),
        ({"capacity": None}, "Please enter a value for 'capacity'"),
        ({"temp_c": "abc"}, "'temp_c' must be a number"),
        ({"bikes_now": 30}, "cannot be more than"),
    ],
)
def test_app_gives_a_clear_error_for_bad_input(tables, change, message):
    _, train, _, _, _ = tables
    model = fit_model(Config(), train)
    with pytest.raises(InputError, match=message):
        predict_chance(model, {**GOOD_STATION, **change})


def test_app_reports_a_missing_input_key(tables):
    _, train, _, _, _ = tables
    model = fit_model(Config(), train)
    values = dict(GOOD_STATION)
    del values["hour"]
    with pytest.raises(InputError, match="'hour'"):
        predict_chance(model, values)

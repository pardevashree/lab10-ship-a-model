# stationwatch: will this station run out of bikes?

Model card: [registry/v0002/MODEL_CARD.md](registry/v0002/MODEL_CARD.md)

Run: `$env:MODEL_ROOT = "registry"; $env:MODEL_VERSION = "v0002"; python -m stationwatch.serve`

## What it does

Lakeshore Bike Share stations sometimes run out of bikes. stationwatch gives the chance that a station runs out in the next hour, so a van can be sent early. It trains on 6,000 invented station-hour records, saves models as versions, writes a model card for each version, and serves the chosen version in a Gradio app.

## How to run it (conda, the sweep, the app, pytest)

Run every command from the repository root.

1. Create the environment:

        conda env create -f environment.yml
        conda activate lab10-ship-a-model

2. Run the sweep (baseline plus nine runs, writes `reports/results.csv` and `reports/choice.json`):

        python -m stationwatch.cli --config configs/base.yaml sweep

3. Score the test rows once for the chosen model (writes `reports/final.json`, reuses the saved version if it already exists):

        python -m stationwatch.cli --config configs/base.yaml final

4. Save a candidate version without scoring the test rows:

        python -m stationwatch.cli --config configs/base.yaml save

5. Start the app (see "Running the app"), then write the evidence file:

        python -m stationwatch.cli --config configs/base.yaml app-check

6. Run the checks:

        python -m ruff format --check .
        python -m ruff check .
        python -m pytest

## Configuration (the order of precedence, and .env.example)

Settings are read in this order, weakest first:

1. defaults in the code (`Config` in `src/stationwatch/config.py`)
2. a YAML file (`configs/base.yaml`, `configs/forest.yaml`)
3. `STATIONWATCH_*` environment variables, for example `STATIONWATCH_SEED=7`
4. command-line options, for example `--seed 7`

A later source beats an earlier one. A misspelled or invalid setting stops the run with a clear message. `.env.example` lists the settings with no secret values. The code does not read a `.env` file by itself, so set the variables in your terminal. `.env` is ignored by git.

## Data and split

`bike_data.py` is given and unchanged. It makes 6,000 invented station-hour rows. About 25% have the label 1 (the station ran out of bikes). The rows are split once, stratified and with a fixed seed: 3,600 training, 1,200 validation and 1,200 test rows. A fingerprint (a hash) of the training rows is saved with every run and every version. Models are chosen on the validation rows. The test rows are scored once, for the chosen model only.

## Experiments (what you tried, how you chose, the seeds)

I scored the most-common-label baseline and nine runs on the same validation rows: logistic regression (C = 0.1, 1, 10, and threshold 0.3) and random forest (depth 3, 6, 10, 200 trees, and threshold 0.3). I chose on **F1 for the label 1**, because accuracy is misleading when 3 rows in 4 are 0: the baseline gets 75% accuracy and finds no empty stations. F1 balances recall and precision.

The best validation F1 was 0.683 (logistic regression, threshold 0.3). The random forest with depth 6 and threshold 0.3 scored 0.677, which is within 0.01, so the two are effectively tied. I kept the logistic regression because its score was higher and it is simpler. I repeated the chosen settings on seeds 42, 43 and 44. Logistic regression gives the same answer for every seed, so the range is 0. Every run is in `reports/results.csv`.

## Versions (what each version is, and the pickle warning)

- `v0001`: logistic regression, threshold 0.5. A candidate. Test rows not scored.
- `v0002`: logistic regression, threshold 0.3. The chosen model. **This is the version I ship.** Test rows scored once.

Each version folder holds `model.joblib`, `metadata.json` (settings, metrics, data fingerprint, library versions, model hash) and `MODEL_CARD.md`. A save never overwrites a version, and loading refuses a model file whose hash does not match.

**Warning:** `.joblib` files are pickles. Loading a pickle from someone else can run their code. Only load files that this project saved. Never load a model file from another person.

## Running the app (environment variables, which version you ship)

        $env:MODEL_ROOT = "registry"
        $env:MODEL_VERSION = "v0002"
        python -m stationwatch.serve

        In cmd, use: set MODEL_ROOT=registry and set MODEL_VERSION=v0002

Then open http://127.0.0.1:7860. The app prints which version it serves when it starts. If you save a new version and forget to change `MODEL_VERSION`, the app keeps serving the old one. I ship **v0002**. `reports/app_check.txt` shows the start line, one prediction and the two clear error messages.

## Tests

`python -m pytest` runs 16 test functions (28 cases). They cover configuration precedence, bad and misspelled settings, the split, repeatable metrics and fingerprints, the model against the baseline, the run log, versions, the hash check, the model card, and the app.

## Limitations

The data is invented, so the model has not seen real stations, other cities, other seasons, or hours outside 5 to 22. It does not use nearby stations. Its chances were not checked for calibration. It still misses about 1 empty station in 5 and raises false alarms (see the model card). The threshold 0.3 was picked from a few values on the validation rows.
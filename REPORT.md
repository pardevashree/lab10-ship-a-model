# Hand-over note: stationwatch

**What it is.** stationwatch estimates the chance that a bike station runs out of bikes in the next hour, so a van can be sent early. I ship version **v0002**, a logistic regression with a warning threshold of 0.3. Start the app with:

    $env:MODEL_ROOT = "registry"; $env:MODEL_VERSION = "v0002"; python -m stationwatch.serve

**How I chose it.** About 1 in every 4 rows in the data (one row is one station in one hour) is labelled 'runs empty'. So accuracy is misleading. A model that always says "no" gets 75% accuracy and finds no empty stations. I chose on F1 for the "runs empty" label, on the validation rows, because it balances catching empty stations (recall) and avoiding false alarms (precision). I scored the most-common-label baseline and nine runs of two model types. The logistic regression (threshold 0.3) had the highest validation F1, 0.683. The random forest (depth 6, threshold 0.3) scored 0.677, within 0.01, so the two are effectively tied and I cannot say which is better. I kept the logistic regression because its score was higher and it is simpler.

**What it scores.** Over three seeds the validation F1 mean was 0.683 and the range was 0.683 to 0.683. Logistic regression gives the same answer for every seed, so this range does not show how a different split would change the result. On the test rows, scored once, the F1 is 0.71, recall 0.78 and precision 0.64. Accuracy alone hides the real picture: the baseline has 75% accuracy but finds 0 of the 302 empty stations. This model catches 237, misses 65, and raises 133 false alarms.

**How to trace and repeat it.** Each version's `metadata.json` (for example `registry/v0002`) records the settings, the data fingerprint, the library versions, the code version and the model file hash. To recreate `reports/`, run from the repository root:

    python -m stationwatch.cli --config configs/base.yaml sweep
    python -m stationwatch.cli --config configs/base.yaml final
    python -m stationwatch.cli --config configs/base.yaml app-check

**Where it fails and what I did not test.** About 1 empty station in 5 is still missed, and about 1 warning in 3 is a false alarm, so a van may go out when it is not needed. The data is invented. I did not test real stations, other cities or seasons, nearby stations, or calibration. I picked the threshold 0.3 from a few values using the validation rows.
# Model card: stationwatch v0002

## Intended use

Warn the operations team, one hour ahead, that a bike station may run out of bikes, so a van can be sent early. The model gives a chance between 0 and 1. A warning is raised when the chance is at least 0.3.

Not for: real stations without a new check. The training data is invented.

## Model

- Type: Logistic regression (regularisation C = 1.0)
- Seed: 42
- Inputs: hour, weekday, temp_c, rain_mm, capacity, bikes_now, event_nearby, minutes_since_restock
- Models were compared on: f1 of the validation rows
- Code version: 0bb8eb5bf704840f267e10c47255c5808d6d0177
- Libraries: scikit-learn 1.9.1, numpy 2.5.5, Python 3.12.16
- Model file hash (sha256): cf67c199305f4c7dfc14426c46f13cfe441e3eb388c2f6a782db731ebc5eb9f4

## Data

Invented station-hour records. Stratified split with a fixed seed: 3600 training, 1200 validation, 1200 test rows. About 25% of training rows are labelled 1 (the station ran out of bikes).
Training rows fingerprint: 24a2a70e280778c7269c8245b7759d8eeba7e21624f9df8c4b64b8df5eefb1e6

## Results

Validation rows (the rows used to compare models):

| | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline (most common label) | 0.75 | 0.00 | 0.00 | 0.00 |
| This model | 0.82 | 0.62 | 0.77 | 0.68 |

Over 3 seeds, validation f1 had a mean of 0.683 and a range of 0.683 to 0.683.

Test rows. The test rows were scored once, for this model only:

| | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline (most common label) | 0.75 | 0.00 | 0.00 | 0.00 |
| This model | 0.83 | 0.64 | 0.78 | 0.71 |

Where it does worst (on the test rows): of 302 stations that ran empty, the model missed 65. It raised 133 false alarms on 898 stations that did not run empty.

## Limits

- The model has only seen invented data, not real Lakeshore stations.
- It has not seen other cities, seasons, or hours outside 5 to 22.
- It does not know about nearby stations or bike moves between them.
- Its chances were not checked for calibration.
- It was trained on rows that follow one pattern. If real use changes, re-check it.

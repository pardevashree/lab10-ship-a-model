"""The model card, written from the saved metadata (never by hand)."""

HEADINGS = ("Intended use", "Model", "Data", "Results", "Limits")


def _row(label, m):
    return (
        f"| {label} | {m['accuracy']:.2f} | {m['precision']:.2f} "
        f"| {m['recall']:.2f} | {m['f1']:.2f} |"
    )


def _table(rows):
    head = [
        "| | Accuracy | Precision | Recall | F1 |",
        "|---|---|---|---|---|",
    ]
    return head + [_row(label, m) for label, m in rows]


def render_card(meta):
    s = meta["settings"]
    m = meta["metrics"]
    sizes = meta["split_sizes"]
    libs = meta["library_versions"]
    if s["model_type"] == "logreg":
        kind = "Logistic regression"
        detail = f"regularisation C = {s['logreg_c']}"
    else:
        kind = "Random forest"
        detail = f"{s['forest_trees']} trees, max depth {s['forest_max_depth']}"

    lines = [
        f"# Model card: stationwatch {meta.get('version', '(not saved yet)')}",
        "",
        "## Intended use",
        "",
        "Warn the operations team, one hour ahead, that a bike station may run "
        "out of bikes, so a van can be sent early. The model gives a chance "
        f"between 0 and 1. A warning is raised when the chance is at least "
        f"{s['threshold']}.",
        "",
        "Not for: real stations without a new check. The training data is invented.",
        "",
        "## Model",
        "",
        f"- Type: {kind} ({detail})",
        f"- Seed: {s['seed']}",
        f"- Inputs: {', '.join(meta['features'])}",
        f"- Models were compared on: {meta['metric_chosen_on']} of the validation rows",
        f"- Code version: {meta['code_version']}",
        f"- Libraries: scikit-learn {libs['scikit-learn']}, "
        f"numpy {libs['numpy']}, Python {libs['python']}",
        f"- Model file hash (sha256): {meta.get('model_sha256', '(not saved yet)')}",
        "",
        "## Data",
        "",
        "Invented station-hour records. Stratified split with a fixed seed: "
        f"{sizes['train']} training, {sizes['validation']} validation, "
        f"{sizes['test']} test rows. About {sizes['train_positive_rate']:.0%} "
        "of training rows are labelled 1 (the station ran out of bikes).",
        f"Training rows fingerprint: {meta['data_fingerprint']}",
        "",
        "## Results",
        "",
        "Validation rows (the rows used to compare models):",
        "",
    ]
    lines += _table(
        [
            ("Baseline (most common label)", m["baseline_validation"]),
            ("This model", m["validation"]),
        ]
    )
    seeds = m.get("validation_seeds")
    if seeds:
        lines += [
            "",
            f"Over {len(seeds['seeds'])} seeds, validation {seeds['metric']} had a "
            f"mean of {seeds['mean']:.3f} and a range of {seeds['min']:.3f} "
            f"to {seeds['max']:.3f}.",
        ]
    if m.get("test"):
        lines += [
            "",
            "Test rows. The test rows were scored once, for this model only:",
            "",
        ]
        lines += _table(
            [
                ("Baseline (most common label)", m["baseline_test"]),
                ("This model", m["test"]),
            ]
        )
        worst, where = m["test"], "test"
    else:
        lines += ["", "The test rows were not scored for this version."]
        worst, where = m["validation"], "validation"
    lines += [
        "",
        f"Where it does worst (on the {where} rows): of {worst['positives']} "
        f"stations that ran empty, the model missed {worst['missed']}. It raised "
        f"{worst['false_alarms']} false alarms on "
        f"{worst['n'] - worst['positives']} stations that did not run empty.",
        "",
        "## Limits",
        "",
        "- The model has only seen invented data, not real Lakeshore stations.",
        "- It has not seen other cities, seasons, or hours outside 5 to 22.",
        "- It does not know about nearby stations or bike moves between them.",
        "- Its chances were not checked for calibration.",
        "- It was trained on rows that follow one pattern. If real use changes, "
        "re-check it.",
        "",
    ]
    return "\n".join(lines)

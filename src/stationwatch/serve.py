"""The Gradio app. Settings come from MODEL_ROOT and MODEL_VERSION."""

import math
import os
import sys

import pandas as pd

from stationwatch.data import FEATURES
from stationwatch.registry import RegistryError, load_version

INPUT_RANGES = {
    "hour": (5, 22),
    "weekday": (0, 6),
    "temp_c": (-16.7, 49.5),
    "rain_mm": (0, 5),
    "capacity": (15, 35),
    "bikes_now": (0, 35),
    "event_nearby": (0, 1),
    "minutes_since_restock": (0, 719),
}


class InputError(ValueError):
    """An input is missing or out of range. The text is safe to show."""


def check_inputs(values):
    clean = {}
    for name, (low, high) in INPUT_RANGES.items():
        raw = values.get(name)
        if raw is None or raw == "":
            raise InputError(f"Please enter a value for '{name}'.")
        try:
            number = float(raw)
        except (TypeError, ValueError):
            raise InputError(f"'{name}' must be a number, got {raw!r}.") from None
        if math.isnan(number) or not low <= number <= high:
            raise InputError(f"'{name}' must be between {low} and {high}, got {raw}.")
        clean[name] = number
    if clean["bikes_now"] > clean["capacity"]:
        raise InputError("'bikes_now' cannot be more than 'capacity'.")
    return clean


def predict_chance(model, values):
    """The chance (0 to 1) that the station runs empty in the next hour."""
    clean = check_inputs(values)
    row = pd.DataFrame([clean], columns=FEATURES)
    return float(model.predict_proba(row)[0, 1])


def startup_line(meta, root):
    return (
        f"stationwatch serving {meta['version']} from '{root}' "
        f"(model sha256 {meta['model_sha256'][:12]})"
    )


def failure_message(error):
    return f"Cannot start the app: {error}"


def build_app(model, meta):
    import gradio as gr

    threshold = meta["settings"]["threshold"]

    def predict(*values):
        try:
            chance = predict_chance(model, dict(zip(FEATURES, values, strict=True)))
        except InputError as error:
            return str(error)
        text = f"Chance this station runs out of bikes in the next hour: {chance:.0%}."
        if chance >= threshold:
            text += " WARNING: consider sending a van."
        return text

    return gr.Interface(
        fn=predict,
        inputs=[gr.Number(label=name) for name in FEATURES],
        outputs=gr.Textbox(label="Result"),
        title=f"stationwatch {meta['version']}: will this station run out of bikes?",
    )


def main(env=None):
    env = os.environ if env is None else env
    root = env.get("MODEL_ROOT", "registry")
    version = env.get("MODEL_VERSION", "latest")
    try:
        model, meta = load_version(root, version)
    except RegistryError as error:
        print(failure_message(error))
        return 1
    print(startup_line(meta, root))
    build_app(model, meta).launch(server_name="127.0.0.1", server_port=7860)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Data: load the table, split it once, fingerprint the training rows."""

import hashlib

import pandas as pd
from bike_data import make_station_hours
from sklearn.model_selection import train_test_split

FEATURES = [
    "hour",
    "weekday",
    "temp_c",
    "rain_mm",
    "capacity",
    "bikes_now",
    "event_nearby",
    "minutes_since_restock",
]
LABEL = "runs_empty"


def load_table():
    """The 6,000 invented rows. Default arguments, so everyone gets the same rows."""
    return make_station_hours()


def split_data(df, seed):
    """Stratified 60/20/20 split into train, validation and test rows."""
    train, rest = train_test_split(
        df, test_size=0.4, stratify=df[LABEL], random_state=seed
    )
    validation, test = train_test_split(
        rest, test_size=0.5, stratify=rest[LABEL], random_state=seed
    )
    return train, validation, test


def fingerprint(df):
    """A short hash of the rows (and their index) so a run can name its data."""
    digest = hashlib.sha256()
    digest.update(",".join(map(str, df.columns)).encode())
    digest.update(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())
    return digest.hexdigest()

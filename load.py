import numpy as np
import pandas as pd


def load_data(file_path):
    """Read the CSV, drop filename and length.
    Return features (1000 x 57), labels (0..9) and genre_names."""
    table = pd.read_csv(file_path)
    table = table.drop(columns=["filename", "length"])

    # Sorted genre names give every genre a fixed number (blues = 0, ..., rock = 9)
    genre_names = sorted(table["label"].unique())
    genre_to_number = {name: number for number, name in enumerate(genre_names)}

    labels = table["label"].map(genre_to_number).to_numpy(dtype=int)
    features = table.drop(columns=["label"]).to_numpy(dtype=float)

    return features, labels, genre_names

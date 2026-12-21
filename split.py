import numpy as np


def split_data(features, labels, random_seed=42):
    """Stratified random split: 70% train, 15% validation, 15% test.
    Return train_features, val_features, test_features,
    train_labels, val_labels, test_labels."""
    pass


def standardize_data(train_features, val_features, test_features):
    """Standardize all sets using the TRAINING mean and std only."""
    pass


def one_hot_encode(labels, number_of_classes):
    """Turn each label into a vector, e.g. 2 -> [0, 0, 1, 0, ...]."""
    pass

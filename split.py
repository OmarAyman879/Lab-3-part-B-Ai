import numpy as np


def split_data(features, labels, random_seed=42):
    """Stratified random split: 70% train, 15% validation, 15% test.
    Return train_features, val_features, test_features,
    train_labels, val_labels, test_labels."""
    random_generator = np.random.default_rng(random_seed)
    train_indices, val_indices, test_indices = [], [], []

    # Split every genre separately, so all three sets have the same class balance
    for genre in np.unique(labels):
        genre_indices = random_generator.permutation(np.where(labels == genre)[0])

        train_size = round(0.70 * len(genre_indices))
        val_size = round(0.15 * len(genre_indices))

        train_indices.extend(genre_indices[:train_size])
        val_indices.extend(genre_indices[train_size:train_size + val_size])
        test_indices.extend(genre_indices[train_size + val_size:])

    # Mix the genres inside each set
    train_indices = random_generator.permutation(train_indices)
    val_indices = random_generator.permutation(val_indices)
    test_indices = random_generator.permutation(test_indices)

    return (features[train_indices], features[val_indices], features[test_indices],
            labels[train_indices], labels[val_indices], labels[test_indices])


def standardize_data(train_features, val_features, test_features):
    """Standardize all sets using the TRAINING mean and std only."""
    mean = train_features.mean(axis=0)
    std = train_features.std(axis=0)
    std[std == 0] = 1.0  # a constant feature would otherwise divide by zero

    return ((train_features - mean) / std,
            (val_features - mean) / std,
            (test_features - mean) / std)


def one_hot_encode(labels, number_of_classes):
    """Turn each label into a vector, e.g. 2 -> [0, 0, 1, 0, ...]."""
    return np.eye(number_of_classes)[labels]

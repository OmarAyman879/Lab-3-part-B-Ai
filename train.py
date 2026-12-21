import numpy as np
import neural_network


def create_mini_batches(features, one_hot_labels, batch_size, random_generator):
    """Shuffle the data and cut it into mini-batches."""
    pass


def train_model(train_features, train_one_hot, val_features, val_one_hot,
                layer_sizes, learning_rate, batch_size, max_epochs,
                patience, use_early_stopping=True):
    """For each epoch: train on all mini-batches, then record the
    training and validation loss.
    Early stopping: if validation loss does not improve for
    `patience` epochs, stop. Keep a copy of the best weights.
    Return weights, biases, train_losses, val_losses, stopped_epoch."""
    pass

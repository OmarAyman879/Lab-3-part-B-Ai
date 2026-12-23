import numpy as np
import neural_network


def create_mini_batches(features, one_hot_labels, batch_size, random_generator):
    """Shuffle the data, then cut it into small groups (mini-batches).
    Return a list of (batch_features, batch_labels) pairs."""
    number_of_samples = features.shape[0]
    shuffled_order = random_generator.permutation(number_of_samples)
    shuffled_features = features[shuffled_order]
    shuffled_labels = one_hot_labels[shuffled_order]

    mini_batches = []
    for start_index in range(0, number_of_samples, batch_size):
        end_index = start_index + batch_size
        batch_features = shuffled_features[start_index:end_index]
        batch_labels = shuffled_labels[start_index:end_index]
        mini_batches.append((batch_features, batch_labels))
    return mini_batches


def calculate_loss(features, one_hot_labels, weights, biases):
    """Average cross-entropy loss over a whole dataset."""
    probabilities, _ = neural_network.forward_pass(features, weights, biases)
    return neural_network.cross_entropy_loss(probabilities, one_hot_labels)


def copy_parameters(weights, biases):
    """Make a separate copy, so later training steps do not change it."""
    weights_copy = [weight_matrix.copy() for weight_matrix in weights]
    biases_copy = [bias_vector.copy() for bias_vector in biases]
    return weights_copy, biases_copy


def train_model(train_features, train_one_hot, val_features, val_one_hot,
                layer_sizes, learning_rate, batch_size, max_epochs,
                patience, use_early_stopping=True, random_seed=42):
    """Train the network with mini-batch gradient descent.

    Every epoch:
      1. go over all mini-batches (forward, backward, update)
      2. measure the training loss and the validation loss

    Early stopping: if the validation loss did not improve for `patience`
    epochs in a row, stop and go back to the best weights.

    Return: weights, biases, train_losses, val_losses, stopped_epoch
    (stopped_epoch counts from 1; it equals max_epochs if training never stopped early)
    """
    random_generator = np.random.default_rng(random_seed)
    weights, biases = neural_network.initialize_weights(layer_sizes, random_seed)

    train_losses = []
    val_losses = []

    best_val_loss = float("inf")
    best_weights, best_biases = copy_parameters(weights, biases)
    epochs_without_improvement = 0
    stopped_epoch = max_epochs

    for epoch in range(1, max_epochs + 1):
        # 1. One pass over all the training data
        mini_batches = create_mini_batches(train_features, train_one_hot,
                                           batch_size, random_generator)
        for batch_features, batch_labels in mini_batches:
            probabilities, saved_values = neural_network.forward_pass(
                batch_features, weights, biases)
            weight_gradients, bias_gradients = neural_network.backward_pass(
                saved_values, probabilities, batch_labels, weights)
            weights, biases = neural_network.update_weights(
                weights, biases, weight_gradients, bias_gradients, learning_rate)

        # 2. Measure the losses at the end of the epoch
        train_loss = calculate_loss(train_features, train_one_hot, weights, biases)
        val_loss = calculate_loss(val_features, val_one_hot, weights, biases)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # 3. Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights, best_biases = copy_parameters(weights, biases)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if use_early_stopping and epochs_without_improvement >= patience:
            stopped_epoch = epoch
            break

    # With early stopping we keep the BEST weights (not the last ones)
    if use_early_stopping:
        weights, biases = best_weights, best_biases

    return weights, biases, train_losses, val_losses, stopped_epoch
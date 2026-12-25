import numpy as np


def initialize_weights(layer_sizes, random_seed=42):
    """layer_sizes example: [57, 128, 64, 10]
    Return a list of weight matrices and a list of bias vectors."""
    random_generator = np.random.default_rng(random_seed)
    weights, biases = [], []

    for inputs, outputs in zip(layer_sizes[:-1], layer_sizes[1:]):
        # He initialization: suited to ReLU, keeps the signal size stable across layers
        weights.append(random_generator.standard_normal((inputs, outputs))
                       * np.sqrt(2.0 / inputs))
        biases.append(np.zeros(outputs))

    return weights, biases


def relu(values):
    return np.maximum(0, values)


def relu_derivative(values):
    # 1 where the value is positive, 0 elsewhere
    return (values > 0).astype(float)


def softmax(scores):
    """Turn output scores into probabilities (each row sums to 1)."""
    # Subtracting the row maximum avoids overflow and does not change the result
    exponentials = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def forward_pass(batch_features, weights, biases):
    """ReLU in hidden layers, softmax in the output layer.
    Return probabilities and the values saved for backpropagation."""
    layer_inputs = []    # what goes INTO each layer
    weighted_sums = []   # X.W + b of each layer, before the activation

    activations = batch_features
    for layer_index in range(len(weights)):
        layer_inputs.append(activations)
        weighted_sum = activations @ weights[layer_index] + biases[layer_index]
        weighted_sums.append(weighted_sum)

        if layer_index < len(weights) - 1:
            activations = relu(weighted_sum)

    probabilities = softmax(weighted_sums[-1])
    return probabilities, (layer_inputs, weighted_sums)


def cross_entropy_loss(probabilities, one_hot_labels):
    """Return the average loss of the batch."""
    safe_probabilities = np.clip(probabilities, 1e-12, 1.0)  # avoid log(0)
    return float(-np.mean(np.sum(one_hot_labels * np.log(safe_probabilities), axis=1)))


def backward_pass(saved_values, probabilities, one_hot_labels, weights):
    """Backpropagation.
    Return weight_gradients and bias_gradients for every layer."""
    layer_inputs, weighted_sums = saved_values
    weight_gradients = [None] * len(weights)
    bias_gradients = [None] * len(weights)

    # For softmax + cross-entropy, the gradient at the output is simply (p - y).
    # Dividing by the batch size matches the AVERAGE loss.
    delta = (probabilities - one_hot_labels) / one_hot_labels.shape[0]

    # Walk from the last layer back to the first (chain rule)
    for layer_index in reversed(range(len(weights))):
        weight_gradients[layer_index] = layer_inputs[layer_index].T @ delta
        bias_gradients[layer_index] = delta.sum(axis=0)

        if layer_index > 0:
            delta = (delta @ weights[layer_index].T
                     * relu_derivative(weighted_sums[layer_index - 1]))

    return weight_gradients, bias_gradients


def update_weights(weights, biases, weight_gradients, bias_gradients, learning_rate):
    """One gradient descent step."""
    new_weights = [w - learning_rate * g for w, g in zip(weights, weight_gradients)]
    new_biases = [b - learning_rate * g for b, g in zip(biases, bias_gradients)]
    return new_weights, new_biases


def predict(features, weights, biases):
    """Return the class with the highest probability for each clip."""
    probabilities, _ = forward_pass(features, weights, biases)
    return np.argmax(probabilities, axis=1)


def calculate_accuracy(predicted_labels, true_labels):
    return float(np.mean(predicted_labels == true_labels))

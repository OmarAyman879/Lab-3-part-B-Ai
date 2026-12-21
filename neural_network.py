import numpy as np


def initialize_weights(layer_sizes, random_seed=42):
    """layer_sizes example: [57, 128, 64, 10]
    Return a list of weight matrices and a list of bias vectors."""
    pass


def relu(values):
    pass


def relu_derivative(values):
    pass


def softmax(scores):
    """Turn output scores into probabilities (each row sums to 1)."""
    pass


def forward_pass(batch_features, weights, biases):
    """ReLU in hidden layers, softmax in the output layer.
    Return probabilities and the values saved for backpropagation."""
    pass


def cross_entropy_loss(probabilities, one_hot_labels):
    """Return the average loss of the batch."""
    pass


def backward_pass(saved_values, probabilities, one_hot_labels, weights):
    """Backpropagation.
    Return weight_gradients and bias_gradients for every layer."""
    pass


def update_weights(weights, biases, weight_gradients, bias_gradients, learning_rate):
    """One gradient descent step."""
    pass


def predict(features, weights, biases):
    """Return the class with the highest probability for each clip."""
    pass


def calculate_accuracy(predicted_labels, true_labels):
    pass

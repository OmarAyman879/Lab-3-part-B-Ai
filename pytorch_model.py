import numpy as np
import torch
from torch import nn


def build_model(layer_sizes):
    """Linear layers with ReLU in between.
    No softmax at the end: nn.CrossEntropyLoss already includes it."""
    layers = []
    for layer_index in range(len(layer_sizes) - 1):
        layers.append(nn.Linear(layer_sizes[layer_index], layer_sizes[layer_index + 1]))
        is_last_layer = (layer_index == len(layer_sizes) - 2)
        if not is_last_layer:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def train_pytorch_model(model, train_features, train_labels, val_features, val_labels,
                        learning_rate, batch_size, max_epochs, patience, random_seed=42):
    """Mini-batch gradient descent with early stopping (same idea as the NumPy version).
    Labels here are plain numbers 0..9 (not one-hot).
    Return: model (with the best weights), train_losses, val_losses, stopped_epoch"""
    torch.manual_seed(random_seed)

    train_features = torch.tensor(train_features, dtype=torch.float32)
    val_features = torch.tensor(val_features, dtype=torch.float32)
    train_labels = torch.tensor(train_labels, dtype=torch.long)
    val_labels = torch.tensor(val_labels, dtype=torch.long)

    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_model_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    stopped_epoch = max_epochs

    number_of_samples = train_features.shape[0]

    for epoch in range(1, max_epochs + 1):
        model.train()
        shuffled_order = torch.randperm(number_of_samples)
        for start_index in range(0, number_of_samples, batch_size):
            batch_indices = shuffled_order[start_index:start_index + batch_size]
            batch_features = train_features[batch_indices]
            batch_labels = train_labels[batch_indices]

            optimizer.zero_grad()
            batch_loss = loss_function(model(batch_features), batch_labels)
            batch_loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            train_loss = loss_function(model(train_features), train_labels).item()
            val_loss = loss_function(model(val_features), val_labels).item()
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            stopped_epoch = epoch
            break

    model.load_state_dict(best_model_state)
    return model, train_losses, val_losses, stopped_epoch


def evaluate_pytorch_model(model, test_features, test_labels):
    """Return the accuracy on the given data."""
    model.eval()
    with torch.no_grad():
        scores = model(torch.tensor(test_features, dtype=torch.float32))
        predicted_labels = scores.argmax(dim=1).numpy()
    return float(np.mean(predicted_labels == np.asarray(test_labels)))
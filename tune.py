import train
import neural_network

# The values we want to try (all combinations are tested)
HIDDEN_LAYER_OPTIONS = [[64], [128], [128, 64]]
LEARNING_RATE_OPTIONS = [0.01, 0.05, 0.1]
BATCH_SIZE_OPTIONS = [32, 64]

MAX_EPOCHS = 300
PATIENCE = 20


def tune_hyperparameters(train_features, train_one_hot,
                         val_features, val_labels, val_one_hot):
    """Try every combination of hidden layers, learning rate and batch size.
    The best one is chosen using the VALIDATION set only (never the test set).
    Return best_settings (a dictionary)."""
    input_size = train_features.shape[1]
    number_of_classes = train_one_hot.shape[1]

    best_settings = None
    best_val_accuracy = -1.0

    print("hidden layers | learning rate | batch size | val accuracy | val loss | epochs")

    for hidden_layers in HIDDEN_LAYER_OPTIONS:
        for learning_rate in LEARNING_RATE_OPTIONS:
            for batch_size in BATCH_SIZE_OPTIONS:
                layer_sizes = [input_size] + hidden_layers + [number_of_classes]

                weights, biases, train_losses, val_losses, stopped_epoch = train.train_model(
                    train_features, train_one_hot, val_features, val_one_hot,
                    layer_sizes, learning_rate, batch_size,
                    MAX_EPOCHS, PATIENCE, use_early_stopping=True)

                predicted_labels = neural_network.predict(val_features, weights, biases)
                val_accuracy = neural_network.calculate_accuracy(predicted_labels, val_labels)
                best_val_loss = min(val_losses)

                print(f"{str(hidden_layers):13} | {learning_rate:13} | {batch_size:10} | "
                      f"{val_accuracy:12.4f} | {best_val_loss:8.4f} | {stopped_epoch}")

                if val_accuracy > best_val_accuracy:
                    best_val_accuracy = val_accuracy
                    best_settings = {
                        "layer_sizes": layer_sizes,
                        "learning_rate": learning_rate,
                        "batch_size": batch_size,
                        "val_accuracy": val_accuracy,
                    }

    print("Best settings:", best_settings)
    return best_settings
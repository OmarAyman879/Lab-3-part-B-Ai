import sys

import load
import split
import neural_network
import train
import tune
import plots

SOFTMAX_LEARNING_RATES = [0.01, 0.05, 0.1]


def main():
    # 1. Load the data (the CSV path can be given on the command line)
    file_path = sys.argv[1] if len(sys.argv) > 1 else "features_30_sec.csv"
    features, labels, genre_names = load.load_data(file_path)
    number_of_classes = len(genre_names)

    # 2. Split, standardize, one-hot encode
    (train_features, val_features, test_features,
     train_labels, val_labels, test_labels) = split.split_data(features, labels, random_seed=42)
    train_features, val_features, test_features = split.standardize_data(
        train_features, val_features, test_features)
    train_one_hot = split.one_hot_encode(train_labels, number_of_classes)
    val_one_hot = split.one_hot_encode(val_labels, number_of_classes)

    # 3. Tune hyperparameters on the validation set
    best = tune.tune_hyperparameters(train_features, train_one_hot,
                                     val_features, val_labels, val_one_hot)
    layer_sizes = best["layer_sizes"]
    learning_rate = best["learning_rate"]
    batch_size = best["batch_size"]

    # 4. Train WITH early stopping, then plot
    weights, biases, train_losses, val_losses, stopped_epoch = train.train_model(
        train_features, train_one_hot, val_features, val_one_hot,
        layer_sizes, learning_rate, batch_size,
        tune.MAX_EPOCHS, tune.PATIENCE, use_early_stopping=True)
    plots.plot_losses(train_losses, val_losses, stopped_epoch,
                      "With early stopping", "loss_with_early_stopping.png")
    best_epoch = val_losses.index(min(val_losses)) + 1
    print(f"\nWith early stopping: stopped at epoch {stopped_epoch}, "
          f"best weights from epoch {best_epoch}")

    # 5. Train WITHOUT early stopping, then plot
    full_weights, full_biases, full_train_losses, full_val_losses, last_epoch = train.train_model(
        train_features, train_one_hot, val_features, val_one_hot,
        layer_sizes, learning_rate, batch_size,
        tune.MAX_EPOCHS, tune.PATIENCE, use_early_stopping=False)
    plots.plot_losses(full_train_losses, full_val_losses, last_epoch,
                      "Without early stopping", "loss_without_early_stopping.png")
    print(f"Without early stopping: final validation loss {full_val_losses[-1]:.4f} "
          f"(best was {min(full_val_losses):.4f})")

    # 6. Test accuracy (use the early stopping model)
    test_accuracy = neural_network.calculate_accuracy(
        neural_network.predict(test_features, weights, biases), test_labels)
    full_test_accuracy = neural_network.calculate_accuracy(
        neural_network.predict(test_features, full_weights, full_biases), test_labels)

    # 7. Compare with softmax regression (a network with no hidden layer),
    #    trained on the same split; its learning rate is chosen on validation
    softmax_runs = []
    for softmax_rate in SOFTMAX_LEARNING_RATES:
        result = train.train_model(
            train_features, train_one_hot, val_features, val_one_hot,
            [train_features.shape[1], number_of_classes], softmax_rate, batch_size,
            tune.MAX_EPOCHS, tune.PATIENCE, use_early_stopping=True)
        softmax_runs.append((min(result[3]), result[0], result[1]))
    _, softmax_weights, softmax_biases = min(softmax_runs, key=lambda run: run[0])
    softmax_accuracy = neural_network.calculate_accuracy(
        neural_network.predict(test_features, softmax_weights, softmax_biases), test_labels)

    print(f"\nArchitecture: {layer_sizes}")
    print(f"Test accuracy, network with early stopping:    {test_accuracy:.4f}")
    print(f"Test accuracy, network without early stopping: {full_test_accuracy:.4f}")
    print(f"Test accuracy, softmax regression:             {softmax_accuracy:.4f}")

    # Bonus: the same network and settings in PyTorch (skipped if not installed)
    try:
        import pytorch_model
    except ModuleNotFoundError:
        print("PyTorch is not installed, skipping the bonus comparison.")
        return

    pytorch_model.torch.manual_seed(42)  # seed BEFORE the weights are created
    model = pytorch_model.build_model(layer_sizes)
    model, _, _, _ = pytorch_model.train_pytorch_model(
        model, train_features, train_labels, val_features, val_labels,
        learning_rate, batch_size, tune.MAX_EPOCHS, tune.PATIENCE)
    pytorch_accuracy = pytorch_model.evaluate_pytorch_model(model, test_features, test_labels)
    print(f"Test accuracy, PyTorch network:                {pytorch_accuracy:.4f}")


if __name__ == "__main__":
    main()

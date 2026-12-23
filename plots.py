import matplotlib.pyplot as plt


def plot_losses(train_losses, val_losses, stopped_epoch, title, file_name):
    """Plot the training and validation loss against the epochs.
    A vertical line marks the epoch where training stopped."""
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="Training loss")
    plt.plot(epochs, val_losses, label="Validation loss")
    plt.axvline(x=stopped_epoch, color="red", linestyle="--",
                label=f"Training stopped (epoch {stopped_epoch})")

    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.savefig(file_name, dpi=150, bbox_inches="tight")
    plt.close()
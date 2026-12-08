"""Train and evaluate a convolutional network for handwritten digit recognition."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SEED = 42


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(256, 10),
        )

    def forward(self, batch):
        return self.net(batch)


def load_splits(use_mnist, output):
    if use_mnist:
        from torchvision.datasets import MNIST

        train = MNIST(output / "data", train=True, download=True)
        test = MNIST(output / "data", train=False, download=True)
        return (
            train.data.numpy() / 255,
            test.data.numpy() / 255,
            train.targets.numpy(),
            test.targets.numpy(),
            "MNIST",
        )

    with np.load(ROOT / "digits.npz") as data:
        images, labels = data["images"], data["labels"]
    x_train, x_test, y_train, y_test = train_test_split(
        images / 16, labels, test_size=0.2, random_state=SEED, stratify=labels
    )
    return x_train, x_test, y_train, y_test, "UCI Optical Recognition of Handwritten Digits"


def tensors(images, labels):
    return TensorDataset(
        torch.as_tensor(images, dtype=torch.float32).unsqueeze(1),
        torch.as_tensor(labels, dtype=torch.long),
    )


@torch.inference_mode()
def predict_batches(model, images):
    model.eval()
    return torch.cat([model(batch).argmax(1) for batch in images.split(256)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--mnist", action="store_true", help="Download and train on MNIST.")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    output = args.output_dir or (ROOT / "mnist_results" if args.mnist else ROOT)
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    x_train, x_test, y_train, y_test, dataset = load_splits(args.mnist, output)
    x_train, x_val, y_train, y_val = train_test_split(
        x_train, y_train, test_size=0.15, random_state=SEED, stratify=y_train
    )
    loader = DataLoader(tensors(x_train, y_train), batch_size=64, shuffle=True)
    val_images, val_labels = tensors(x_val, y_val).tensors
    test_images, _ = tensors(x_test, y_test).tensors

    model = CNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()
    best_accuracy = -1.0
    losses, accuracies = [], []
    checkpoint = output / "model.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for images, labels in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)

        accuracy = (predict_batches(model, val_images) == val_labels).float().mean().item()
        losses.append(total_loss / len(y_train))
        accuracies.append(accuracy)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_epoch = epoch
            torch.save(
                {"weights": model.state_dict(), "dataset": dataset, "size": int(x_train.shape[1])},
                checkpoint,
            )
        print(f"Epoch {epoch:02d} | loss {losses[-1]:.4f} | validation accuracy {accuracy:.2%}", flush=True)

    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["weights"])
    predictions = predict_batches(model, test_images).numpy()
    report = classification_report(
        y_test, predictions, labels=list(range(10)), output_dict=True, zero_division=0
    )
    report.update(
        dataset=dataset,
        training_samples=len(y_train),
        validation_samples=len(y_val),
        test_samples=len(y_test),
        best_epoch=best_epoch,
        validation_accuracy=best_accuracy,
    )
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    matrix = ConfusionMatrixDisplay.from_predictions(y_test, predictions, cmap="Blues")
    matrix.ax_.set_title("Digit classification · held-out confusion matrix")
    matrix.figure_.savefig(output / "confusion.png", dpi=150, bbox_inches="tight")
    plt.close(matrix.figure_)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    epochs = range(1, args.epochs + 1)
    axes[0].plot(epochs, losses)
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy", title="Training loss")
    axes[1].plot(epochs, accuracies)
    axes[1].axvline(best_epoch, color="gray", linestyle="--", label="Selected epoch")
    axes[1].set(xlabel="Epoch", ylabel="Accuracy", title="Validation accuracy")
    axes[1].legend()
    figure.savefig(output / "learning_curve.png", dpi=150)
    plt.close(figure)
    print(f"{dataset}: test accuracy {report['accuracy']:.2%} ({len(y_test)} samples)")


if __name__ == "__main__":
    main()

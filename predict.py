"""Classify a bundled digit or a centered, light-on-dark grayscale image."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from train import CNN, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--index", type=int, help="Zero-based row index in digits.npz.")
    inputs.add_argument("--image", type=Path, help="Path to an image containing one digit.")
    parser.add_argument("--model", type=Path, default=ROOT / "model.pt")
    args = parser.parse_args()

    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    model = CNN()
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    size = checkpoint["size"]

    if args.image is not None:
        with Image.open(args.image) as image:
            pixels = np.asarray(image.convert("L").resize((size, size), Image.Resampling.BILINEAR)) / 255
    else:
        if size != 8:
            parser.error("--image is required for an MNIST checkpoint")
        index = args.index if args.index is not None else 0
        with np.load(ROOT / "digits.npz") as data:
            labels = data["labels"]
            if not 0 <= index < len(labels):
                parser.error(f"--index must be between 0 and {len(labels) - 1}")
            pixels = data["images"][index] / 16
            print(f"Actual: {labels[index]}")

    image_batch = torch.as_tensor(pixels, dtype=torch.float32)[None, None]
    with torch.inference_mode():
        probabilities = model(image_batch).softmax(1)[0]
    print(f"Predicted: {int(probabilities.argmax())} | Confidence: {float(probabilities.max()):.4f}")


if __name__ == "__main__":
    main()

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader

from autoencoder_model import Autoencoder, PIXEL_DIVISOR

SEED = 42
EPOCHS = 50


def train() -> Autoencoder:
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    data, labels = load_digits(return_X_y=True)
    training, _, _, _ = train_test_split(
        data.astype(np.float32) / PIXEL_DIVISOR,
        labels,
        test_size=0.2,
        random_state=SEED,
        stratify=labels,
    )
    batches = DataLoader(
        torch.from_numpy(training),
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    model = Autoencoder()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()
    model.train()
    for epoch in range(1, EPOCHS + 1):
        total_loss = 0.0
        for digits in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(digits), digits)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(digits)
        if epoch % 10 == 0:
            print(f"Epoch {epoch:02}/{EPOCHS} · training MSE {total_loss / len(training):.6f}")
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description="Train the Day 04 autoencoder on scikit-learn Digits.")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("autoencoder.pth"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists. Pick another path with --output.")
    model = train()
    with NamedTemporaryFile(dir=args.output.parent, suffix=".tmp", delete=False) as temporary:
        staged_output = Path(temporary.name)
    try:
        torch.save({"model_state": model.state_dict(), "normalization_divisor": PIXEL_DIVISOR}, staged_output)
        os.link(staged_output, args.output)
    finally:
        staged_output.unlink()
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()

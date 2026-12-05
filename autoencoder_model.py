import pickle
from pathlib import Path

import numpy as np
import torch
from torch import nn

PIXEL_DIVISOR = 16.0


class Autoencoder(nn.Module):
    """The Day 04 lab autoencoder."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 8))
        self.decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 64), nn.Sigmoid())

    def forward(self, inputs):
        return self.decoder(self.encoder(inputs))


def load_autoencoder(path: Path) -> Autoencoder:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or checkpoint.get("normalization_divisor") != PIXEL_DIVISOR:
            raise ValueError("Expected the Day 04 autoencoder checkpoint.")
        network = Autoencoder()
        network.load_state_dict(checkpoint["model_state"], strict=True)
    except (KeyError, RuntimeError, TypeError, pickle.UnpicklingError, EOFError) as error:
        raise ValueError("The file does not match the Day 04 autoencoder.") from error
    return network.eval()


def _pixels_to_tensor(pixels: np.ndarray) -> torch.Tensor:
    pixels = np.asarray(pixels, dtype=np.float32)
    if pixels.shape != (8, 8) or not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > PIXEL_DIVISOR:
        raise ValueError("Expected an 8 × 8 drawing with pixel values from 0 to 16.")
    return torch.from_numpy(pixels.reshape(1, 64) / PIXEL_DIVISOR)


@torch.inference_mode()
def reconstruct_pixels(model: Autoencoder, pixels: np.ndarray) -> np.ndarray:
    return model(_pixels_to_tensor(pixels)).reshape(8, 8).numpy()


@torch.inference_mode()
def blend_pixels(model: Autoencoder, first: np.ndarray, second: np.ndarray, amount: float) -> np.ndarray:
    if not 0.0 <= amount <= 1.0:
        raise ValueError("Blend amount must be between 0 and 1.")
    first_code = model.encoder(_pixels_to_tensor(first))
    second_code = model.encoder(_pixels_to_tensor(second))
    return model.decoder(torch.lerp(first_code, second_code, amount)).reshape(8, 8).numpy()

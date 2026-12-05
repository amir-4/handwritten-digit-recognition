import pickle
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


class DigitClassifier(nn.Module):
    """Day 04 classifier, including the original state_dict key prefix."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.network(x)


class CheckpointError(ValueError):
    pass


@dataclass(frozen=True)
class LoadedClassifier:
    model: DigitClassifier
    class_names: tuple[str, ...]
    normalization_divisor: float
    best_epoch: int


def load_checkpoint(path: Path) -> LoadedClassifier:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, TypeError, pickle.UnpicklingError, EOFError) as error:
        raise CheckpointError("Could not read the lab checkpoint.") from error

    required = {
        "model_state", "input_features", "num_classes", "normalization_divisor",
        "class_names", "best_epoch",
    }
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise CheckpointError("The file is missing fields from the Day 04 checkpoint.")

    features = checkpoint["input_features"]
    classes = checkpoint["num_classes"]
    divisor = checkpoint["normalization_divisor"]
    if (type(features) is not int or features != 64 or type(classes) is not int or classes != 10
            or type(divisor) not in (int, float) or divisor != 16):
        raise CheckpointError("Expected 64 input features, 10 classes, and a divisor of 16.")

    names = checkpoint["class_names"]
    if not isinstance(names, (list, tuple)) or len(names) != 10:
        raise CheckpointError("Expected ten class names in model output order.")
    class_names = tuple(str(name) for name in names)
    if set(class_names) != set("0123456789"):
        raise CheckpointError("Class names must contain each digit from 0 to 9 once.")

    best_epoch = checkpoint["best_epoch"]
    if type(best_epoch) is not int or best_epoch < 1:
        raise CheckpointError("Expected a positive integer for best_epoch.")

    state = checkpoint["model_state"]
    if not isinstance(state, Mapping):
        raise CheckpointError("Expected a model state dictionary.")

    model = DigitClassifier()
    try:
        model.load_state_dict(state, strict=True)
    except (RuntimeError, TypeError) as error:
        raise CheckpointError("The weights do not match the Day 04 DigitClassifier.") from error
    model.eval()
    return LoadedClassifier(model, class_names, float(divisor), best_epoch)


@torch.inference_mode()
def predict_probabilities(classifier: LoadedClassifier, pixels: np.ndarray) -> np.ndarray:
    pixels = np.asarray(pixels, dtype=np.float32)
    divisor = classifier.normalization_divisor
    if pixels.shape != (8, 8) or not np.isfinite(pixels).all():
        raise ValueError("Expected an 8 × 8 image with finite pixel values.")
    if pixels.min() < 0 or pixels.max() > divisor:
        raise ValueError("Pixel values must be in the lab's 0–16 range.")

    inputs = torch.from_numpy(pixels.reshape(1, 64) / divisor)
    return classifier.model(inputs).softmax(dim=1)[0].numpy()

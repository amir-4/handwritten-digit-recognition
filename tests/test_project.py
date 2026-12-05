import base64
import sys
from io import BytesIO
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageDraw
from streamlit.testing.v1 import AppTest
from torch import nn

from digit_model import CheckpointError, DigitClassifier, load_checkpoint, predict_probabilities
from drawing_preprocessing import DRAWING_SIZE, PNG_PREFIX, prepare_classifier_drawing, prepare_drawing

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def png_data_url(image):
    with BytesIO() as buffer:
        image.save(buffer, format="PNG")
        return PNG_PREFIX + base64.b64encode(buffer.getvalue()).decode("ascii")


def sample_drawing():
    image = Image.new("RGBA", (DRAWING_SIZE, DRAWING_SIZE))
    ImageDraw.Draw(image).rectangle((18, 30, 41, 153), fill="white")
    return image


def save_test_checkpoint(path, **overrides):
    # This fixture checks file compatibility and output mapping independently of training.
    lab_layers = nn.Sequential(
        nn.Linear(64, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(p=0.2),
        nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10),
    )
    with torch.no_grad():
        for parameter in lab_layers.parameters():
            parameter.zero_()
        lab_layers[-1].bias.copy_(torch.arange(10))
    checkpoint = {
        "model_state": {f"network.{key}": value for key, value in lab_layers.state_dict().items()},
        "input_features": 64,
        "num_classes": 10,
        "normalization_divisor": 16,
        "class_names": list(reversed(range(10))),
        "best_epoch": 4,
    }
    checkpoint.update(overrides)
    torch.save(checkpoint, path)


class PreprocessingTests(TestCase):
    def test_drawing_is_centered_with_bright_strokes(self):
        pixels = prepare_drawing(png_data_url(sample_drawing()))
        self.assertEqual(pixels.shape, (8, 8))
        self.assertEqual(pixels.dtype, np.float32)
        self.assertEqual(pixels.min(), 0)
        self.assertGreater(pixels.max(), 8)
        self.assertLessEqual(pixels.max(), 16)
        self.assertTrue(np.all(pixels[:, [0, 1, 6, 7]] == 0))
        np.testing.assert_allclose(pixels[:, 3], pixels[:, 4], atol=0.01)

    def test_invalid_or_empty_drawing(self):
        with self.assertRaisesRegex(ValueError, "Could not read"):
            prepare_drawing(PNG_PREFIX + "!not base64!")
        with self.assertRaisesRegex(ValueError, "drawing size"):
            prepare_drawing(png_data_url(Image.new("RGBA", (8, 8))))
        with self.assertRaisesRegex(ValueError, "Draw a digit"):
            prepare_drawing(png_data_url(Image.new("RGBA", (DRAWING_SIZE, DRAWING_SIZE))))

    def test_classification_keeps_wide_drawings_away_from_side_columns(self):
        image = Image.new("RGBA", (DRAWING_SIZE, DRAWING_SIZE))
        ImageDraw.Draw(image).rectangle((30, 30, 250, 250), fill="white")
        drawing = png_data_url(image)
        classification = prepare_classifier_drawing(drawing)
        reconstruction = prepare_drawing(drawing)

        self.assertTrue(np.all(classification[:, [0, 7]] == 0))
        self.assertTrue(np.all(classification[[0, 7], 3] > 0))
        self.assertTrue(np.all(reconstruction[:, [0, 7]].max(axis=0) > 0))


class CheckpointTests(TestCase):
    def test_exact_architecture(self):
        layers = DigitClassifier().network
        self.assertEqual([type(layer) for layer in layers], [
            nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Dropout, nn.Linear, nn.ReLU, nn.Linear,
        ])
        self.assertEqual(layers[1].num_features, 128)
        self.assertEqual(layers[3].p, 0.2)
        self.assertEqual([(layers[i].in_features, layers[i].out_features) for i in (0, 4, 6)],
                         [(64, 128), (128, 64), (64, 10)])

    def test_checkpoint_and_inference_preprocessing(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "digit_classifier.pth"
            save_test_checkpoint(path)
            classifier = load_checkpoint(path)

        self.assertFalse(any(layer.training for layer in classifier.model.modules()))
        self.assertEqual(classifier.best_epoch, 4)
        pixels = np.arange(64, dtype=np.float32).reshape(8, 8) % 17

        def check_input(_, inputs):
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(inputs[0].device.type, "cpu")
            np.testing.assert_array_equal(inputs[0].numpy(), pixels.reshape(1, 64) / 16)

        with classifier.model.register_forward_pre_hook(check_input):
            probabilities = predict_probabilities(classifier, pixels)
        expected = torch.arange(10, dtype=torch.float32).softmax(dim=0).numpy()
        np.testing.assert_allclose(probabilities, expected)
        self.assertAlmostEqual(float(probabilities.sum()), 1.0)
        self.assertEqual(classifier.class_names[probabilities.argmax()], "0")

    def test_reject_wrong_metadata_wrong_weights_and_corrupt_file(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "digit_classifier.pth"
            save_test_checkpoint(path, normalization_divisor=255)
            with self.assertRaisesRegex(CheckpointError, "divisor of 16"):
                load_checkpoint(path)

            save_test_checkpoint(path, model_state={})
            with self.assertRaisesRegex(CheckpointError, "weights do not match"):
                load_checkpoint(path)

            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(CheckpointError, "Could not read"):
                load_checkpoint(path)


class AppTests(TestCase):
    def test_predict_after_redeploy_with_legacy_preprocessing_in_memory(self):
        legacy = ModuleType("preprocessing")
        legacy.DRAWING_SIZE = DRAWING_SIZE
        legacy.prepare_drawing = prepare_drawing
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            app_path = copyfile(APP_PATH, folder / "app.py")
            save_test_checkpoint(folder / "digit_classifier.pth")
            predict = {"kind": "predict", "png": png_data_url(sample_drawing())}
            with (
                patch.dict(sys.modules, {"preprocessing": legacy}),
                patch("drawing_pad.draw_digit", side_effect=[None, predict]),
            ):
                app = AppTest.from_file(app_path, default_timeout=20).run()
                app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[0].value, "0")

    def test_drawing_pad_without_checkpoint(self):
        with TemporaryDirectory() as folder:
            app = AppTest.from_file(copyfile(APP_PATH, Path(folder) / "app.py"), default_timeout=20).run()
            self.assertFalse(app.exception)
            self.assertIn("digit_classifier.pth", app.info[0].value)
            self.assertEqual(app.subheader[0].value, "Draw a digit")
            self.assertFalse(app.metric)

    def test_predict_and_clear_using_cached_checkpoint(self):
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            app_path = copyfile(APP_PATH, folder / "app.py")
            save_test_checkpoint(folder / "digit_classifier.pth")
            predict = {"kind": "predict", "png": png_data_url(sample_drawing())}
            with (
                patch("digit_model.load_checkpoint", wraps=load_checkpoint) as load,
                patch("drawing_pad.draw_digit", side_effect=[None, predict, None, {"kind": "clear"}]),
            ):
                app = AppTest.from_file(app_path, default_timeout=20).run()
                self.assertFalse(app.exception)
                self.assertFalse(app.metric)
                app.run()
                self.assertEqual(app.metric[0].value, "0")
                self.assertEqual(len(app.get("progress")), 3)
                app.run()
                self.assertEqual(app.metric[0].value, "0")
                app.run()
                self.assertFalse(app.exception)
                self.assertFalse(app.metric)
                load.assert_called_once()

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from streamlit.testing.v1 import AppTest

from autoencoder_model import Autoencoder, PIXEL_DIVISOR, blend_pixels, load_autoencoder, reconstruct_pixels
from test_project import APP_PATH, png_data_url, sample_drawing


class AutoencoderTests(TestCase):
    def test_checkpoint_returns_cpu_eval_model_with_8_value_latent_space(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "autoencoder.pth"
            torch.save({"model_state": Autoencoder().state_dict(), "normalization_divisor": PIXEL_DIVISOR}, path)
            model = load_autoencoder(path)

        self.assertFalse(model.training)
        self.assertEqual(next(model.parameters()).device.type, "cpu")
        with torch.inference_mode():
            self.assertEqual(model.encoder(torch.zeros(1, 64)).shape, (1, 8))
        output = reconstruct_pixels(model, np.zeros((8, 8)))
        self.assertEqual(output.shape, (8, 8))
        self.assertTrue(np.all((0 <= output) & (output <= 1)))

    def test_blend_matches_decoder_of_interpolated_latent_codes(self):
        model = Autoencoder().eval()
        first = np.zeros((8, 8), dtype=np.float32)
        second = np.full((8, 8), PIXEL_DIVISOR, dtype=np.float32)
        np.testing.assert_allclose(blend_pixels(model, first, second, 0), reconstruct_pixels(model, first))
        np.testing.assert_allclose(blend_pixels(model, first, second, 1), reconstruct_pixels(model, second))
        with torch.inference_mode():
            codes = model.encoder(torch.stack([torch.zeros(64), torch.ones(64)]))
            midpoint = model.decoder(codes.mean(dim=0)).reshape(8, 8).numpy()
        np.testing.assert_allclose(blend_pixels(model, first, second, 0.5), midpoint, atol=1e-7)

    def test_blend_ui_keeps_submitted_drawings_when_slider_changes(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            path = folder / "autoencoder.pth"
            torch.save({"model_state": Autoencoder().state_dict(), "normalization_divisor": PIXEL_DIVISOR}, path)
            drawing = {"kind": "predict", "png": png_data_url(sample_drawing())}
            with patch("autoencoder_ui.draw_digit", side_effect=[None, drawing, drawing, None, None, None]):
                app = AppTest.from_file(copyfile(APP_PATH, folder / "app.py"), default_timeout=20).run()
                self.assertFalse(app.exception)
                self.assertEqual(app.slider[0].value, 50)
                app.slider[0].set_value(100).run()
                self.assertFalse(app.exception)
                self.assertIn("A 0%  ·  B 100%", [caption.value for caption in app.caption])

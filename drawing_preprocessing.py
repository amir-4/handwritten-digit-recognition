import base64
import binascii
from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError

DRAWING_SIZE = 320
PNG_PREFIX = "data:image/png;base64,"


def prepare_drawing(data_url: str) -> np.ndarray:
    return _prepare_drawing(data_url, for_classification=False)


def prepare_classifier_drawing(data_url: str) -> np.ndarray:
    return _prepare_drawing(data_url, for_classification=True)


def _prepare_drawing(data_url: str, *, for_classification: bool) -> np.ndarray:
    """Convert the drawing pad's white strokes to bright-on-dark lab pixels."""
    if not isinstance(data_url, str) or not data_url.startswith(PNG_PREFIX) or len(data_url) > 600_000:
        raise ValueError("Could not read the drawing. Clear the pad and try again.")
    try:
        contents = base64.b64decode(data_url[len(PNG_PREFIX):], validate=True)
        with Image.open(BytesIO(contents), formats=("PNG",)) as source:
            if source.size != (DRAWING_SIZE, DRAWING_SIZE):
                raise ValueError("The drawing size changed. Refresh the page and try again.")
            drawing = source.convert("RGBA")
    except (binascii.Error, UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as error:
        raise ValueError("Could not read the drawing. Clear the pad and try again.") from error

    black = Image.new("RGBA", drawing.size, (0, 0, 0, 255))
    ink = np.asarray(Image.alpha_composite(black, drawing).convert("L"), dtype=np.float32)
    peak = float(ink.max())
    if peak < 12:
        raise ValueError("Draw a digit first, then select Predict.")

    rows, cols = np.nonzero(ink >= max(12, peak * 0.1))
    crop = ink[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    crop = Image.fromarray(np.round((crop / peak) * 255.0).astype(np.uint8))

    # Use even dimensions so the fitted digit can sit exactly in the center.
    pixels_per_cell = 16
    canvas_size = 8 * pixels_per_cell
    fit_cells = 7.5 if for_classification else 7
    scale = fit_cells * pixels_per_cell / max(crop.size)
    size = tuple(max(2, 2 * round(length * scale / 2)) for length in crop.size)
    if for_classification:
        # The lab digits fill most rows but leave more space at the sides.
        size = (min(size[0], round(5.5 * pixels_per_cell)), size[1])
    crop = crop.resize(size, Image.Resampling.LANCZOS)
    centered = Image.new("L", (canvas_size, canvas_size))
    centered.paste(crop, ((canvas_size - size[0]) // 2, (canvas_size - size[1]) // 2))
    return np.asarray(centered.resize((8, 8), Image.Resampling.BOX), dtype=np.float32) * (16.0 / 255.0)

from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from drawing_pad import draw_digit
from drawing_preprocessing import prepare_drawing

STYLES = """
<style>
    .st-key-autoencoder_hero {
        padding: 1.25rem 1.5rem;
        border: 1px solid #595180;
        border-radius: 1rem;
        background: radial-gradient(ellipse at top right, #41316c, transparent 75%), #182440;
        margin-bottom: .25rem;
    }
    .st-key-autoencoder_hero h2 { color: #f4eefe; padding-top: 0; }
    .st-key-autoencoder_hero p { color: #e8ddff; }
    .st-key-autoencoder_hero [data-testid="stMarkdownContainer"] p:last-child { margin-bottom: 0; }
</style>
"""


@st.cache_resource(max_entries=1, show_spinner="Loading the autoencoder…")
def cached_autoencoder(path: Path, file_revision: tuple[int, int, int]):
    from autoencoder_model import load_autoencoder

    return load_autoencoder(path)


def autoencoder_studio(checkpoint: Path):
    st.html(STYLES)
    with st.container(key="autoencoder_hero"):
        st.header("Autoencoder Studio")
        st.markdown("See what survives when a drawing is compressed from **64 pixels to 8 numbers** and rebuilt.")

    try:
        metadata = checkpoint.stat()
        revision = (metadata.st_mtime_ns, metadata.st_ctime_ns, metadata.st_size)
        model = cached_autoencoder(checkpoint, revision)
    except FileNotFoundError:
        st.info("Run train_autoencoder.py from the project folder to create autoencoder.pth, then refresh.")
        return
    except (OSError, ImportError, ValueError) as error:
        st.error(f"Could not start the autoencoder. {error}")
        return

    rebuild_tab, blend_tab = st.tabs(["Reconstruct", "Blend"])
    with rebuild_tab:
        show_reconstruction(model)
    with blend_tab:
        show_blend(model)


def submitted_drawing(key: str, label: str, tone: str = "violet", *, compact: bool = False) -> np.ndarray | None:
    action = draw_digit(key=key, enabled=True, label=label, tone=tone, compact=compact)
    state_key = f"{key}_pixels"
    if action:
        st.session_state.pop(state_key, None)
        if action.get("kind") == "predict":
            try:
                st.session_state[state_key] = prepare_drawing(action.get("png", ""))
            except ValueError as error:
                st.warning(str(error))
    return st.session_state.get(state_key)


def pixel_card(title: str, normalized_pixels: np.ndarray, bright: str, caption: str | None = None):
    st.markdown(f"**{title}**")
    grayscale = Image.fromarray(np.rint(normalized_pixels * 255).astype(np.uint8))
    tinted = ImageOps.colorize(grayscale, "#0d162a", bright)
    st.image(tinted.resize((160, 160), Image.Resampling.NEAREST), width=160)
    if caption:
        st.caption(caption)


def show_reconstruction(model):
    from autoencoder_model import PIXEL_DIVISOR, reconstruct_pixels

    left, right = st.columns([1, 1.25], gap="medium")
    with left.container(border=True):
        st.subheader("Draw a digit")
        st.caption("Draw one digit from 0 to 9, then select Reconstruct.")
        pixels = submitted_drawing("rebuild_pad", "Reconstruct")

    with right.container(border=True):
        st.subheader("Before and after")
        if pixels is None:
            st.write("Your 8 × 8 drawing and the rebuilt version will appear here.")
            return

        original = pixels / PIXEL_DIVISOR
        rebuilt = reconstruct_pixels(model, pixels)
        difference = np.abs(original - rebuilt)
        original_col, rebuilt_col, difference_col = st.columns(3, gap="small")
        with original_col:
            pixel_card("Your input", original, "#e5fff8")
        with rebuilt_col:
            pixel_card("Rebuilt", rebuilt, "#e5fff8")
        with difference_col:
            pixel_card("Changed pixels", difference, "#cbadff")
        st.metric("Reconstruction error (MSE)", f"{np.mean(difference ** 2):.4f}")
        st.caption("Brighter purple marks a bigger change. A smaller error means the rebuilt pixels are closer to your input.")


def show_blend(model):
    from autoencoder_model import blend_pixels, reconstruct_pixels

    st.markdown("Draw the same digit in two styles, or try two different digits. Slide from one drawing to the other to explore the shapes in between.")
    first_col, second_col = st.columns(2, gap="medium")
    with first_col.container(border=True):
        st.subheader("Drawing A")
        first = submitted_drawing("blend_pad_a", "Use drawing A", tone="mint", compact=True)
        if first is not None:
            st.caption("A is ready")
    with second_col.container(border=True):
        st.subheader("Drawing B")
        second = submitted_drawing("blend_pad_b", "Use drawing B", compact=True)
        if second is not None:
            st.caption("B is ready")

    with st.container(border=True):
        st.subheader("Mix the two drawings")
        if first is None or second is None:
            st.write("Submit both drawings to unlock the slider.")
            return

        weight = st.slider("Amount of drawing B", 0, 100, 50, format="%d%%", key="blend_amount")
        st.caption(f"A {100 - weight}%  ·  B {weight}%")
        left, middle, right = st.columns(3)
        with left:
            pixel_card("A · rebuilt", reconstruct_pixels(model, first), "#a0f1d4")
        with middle:
            pixel_card("Blend", blend_pixels(model, first, second, weight / 100), "#fff0de")
        with right:
            pixel_card("B · rebuilt", reconstruct_pixels(model, second), "#c6b7ff")
        st.caption("The slider mixes the two eight-number representations, then the decoder turns the mix into pixels.")

from pathlib import Path

import streamlit as st

from drawing_preprocessing import DRAWING_SIZE

ASSETS = Path(__file__).resolve().parent / "drawing_pad"

_pad = st.components.v2.component(
    "digit_studio_pad",
    html="""
    <div class="pad">
        <canvas aria-label="Drawing area for one digit"></canvas>
        <div class="controls">
            <button type="button" class="clear" disabled>Clear</button>
            <button type="button" class="predict" disabled>Predict</button>
        </div>
    </div>
    """,
    css=(ASSETS / "pad.css").read_text(encoding="utf-8"),
    js=(ASSETS / "pad.js").read_text(encoding="utf-8"),
)


def draw_digit(
    *, enabled: bool, key: str = "digit_pad", label: str = "Predict", tone: str = "mint", compact: bool = False,
):
    result = _pad(
        key=key,
        data={"enabled": enabled, "size": DRAWING_SIZE, "label": label, "tone": tone, "compact": compact},
        on_action_change=lambda: None,
    )
    return result.action

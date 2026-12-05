from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from autoencoder_ui import autoencoder_studio
from drawing_pad import draw_digit
from drawing_preprocessing import prepare_classifier_drawing

CHECKPOINT_PATH = Path(__file__).resolve().with_name("digit_classifier.pth")


@st.cache_resource(max_entries=1, show_spinner="Loading the digit model…")
def cached_classifier(path: Path, file_revision: tuple[int, int, int]):
    from digit_model import load_checkpoint

    return load_checkpoint(path)


def get_classifier():
    try:
        details = CHECKPOINT_PATH.stat()
        revision = (details.st_mtime_ns, details.st_ctime_ns, details.st_size)
        return cached_classifier(CHECKPOINT_PATH, revision)
    except FileNotFoundError:
        st.info("Add digit_classifier.pth next to app.py to enable predictions.")
    except ValueError as error:
        st.error(f"Could not read the lab checkpoint. {error}")
    except (ImportError, OSError) as error:
        st.error("Could not start the model. See the PyTorch installation steps in README.md.")
        with st.expander("Technical details"):
            st.text(str(error))
    return None


def main():
    st.set_page_config(page_title="Handwritten Digit Recognition", page_icon="✍️", layout="wide")
    st.html("<style>.stMainBlockContainer { max-width: 70rem; padding-top: 2.75rem; }</style>")
    st.title("Handwritten Digit Recognition")
    st.markdown("Draw a digit to classify it, rebuild it, or blend it with another drawing.")

    classify_tab, autoencoder_tab = st.tabs(["Classify", "Autoencoder"])
    with classify_tab:
        classifier_studio()
    with autoencoder_tab:
        autoencoder_studio(CHECKPOINT_PATH.with_name("autoencoder.pth"))


def classifier_studio():
    classifier = get_classifier()
    drawing_column, result_column = st.columns([1.05, 1], gap="medium")
    with drawing_column.container(border=True):
        st.subheader("Draw a digit")
        st.caption("Use your mouse or finger. Draw one digit, then select Predict.")
        action = draw_digit(enabled=classifier is not None)

    if action:
        st.session_state.pop("digit_result", None)
        st.session_state.pop("digit_error", None)
        if action.get("kind") == "predict" and classifier is not None:
            from digit_model import predict_probabilities

            try:
                pixels = prepare_classifier_drawing(action.get("png", ""))
                probabilities = predict_probabilities(classifier, pixels)
            except ValueError as error:
                st.session_state.digit_error = str(error)
            else:
                st.session_state.digit_result = (pixels, probabilities)

    with result_column.container(border=True):
        st.subheader("Latest prediction")
        error = st.session_state.get("digit_error")
        if error:
            st.warning(error)
        result = st.session_state.get("digit_result")
        if result is None or classifier is None:
            if not error:
                st.write("Your result will appear here after you select Predict.")
            return

        pixels, probabilities = result
        ranked = np.argsort(-probabilities)
        best = ranked[0]
        digit_col, score_col = st.columns(2)
        digit_col.metric("Predicted digit", classifier.class_names[best])
        score_col.metric("Model score", f"{probabilities[best]:.1%}")

        st.markdown("**Most likely digits**")
        for index in ranked[:3]:
            label, probability = classifier.class_names[index], probabilities[index]
            st.progress(float(probability), text=f"{label} · {probability:.1%}")

        with st.expander("All scores and 8 × 8 model input"):
            grayscale = np.rint(pixels * (255.0 / 16.0)).astype(np.uint8)
            preview = Image.fromarray(grayscale).resize((128, 128), Image.Resampling.NEAREST)
            st.image(preview, caption="Grayscale input", width=128)
            for label, probability in zip(classifier.class_names, probabilities):
                st.write(f"{label} · {probability:.1%}")


if __name__ == "__main__":
    main()

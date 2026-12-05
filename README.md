# Handwritten Digit Recognition

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://handwritten-digit-recognition-cfkue8euxhdfhntwl9dygs.streamlit.app/)

A browser-based handwriting lab built with **Streamlit** and **PyTorch**. Draw a digit from 0 to 9 with a mouse or touch. A classifier estimates which digit you drew, and an autoencoder lets you see what survives when the drawing is compressed to eight numbers and reconstructed.

The app extends the Day 04 training and inference lab. The [lab notebook](Training%20%26%20Inference%20lab%20project.ipynb) documents the dataset, model training, and checkpoint evaluation.

## Explore the app

| Mode | Try this | What you get |
| --- | --- | --- |
| **Classify** | Draw a digit and select **Predict**. | A predicted class, the top three model scores, and an expandable view of all ten scores and the 8×8 pixels the classifier received. |
| **Reconstruct** | Open **Autoencoder**, draw a digit, and select **Reconstruct**. | The original 8×8 input, the rebuilt image, a pixel-difference map, and mean squared reconstruction error. |
| **Blend** | Submit two drawings and move the slider between them. | The two reconstructed endpoints and the image decoded from a weighted mix of their latent representations. |

Try classifying a **7**, then draw a **7** and a **0** in **Blend**. At 0% the slider shows the reconstruction of A. At 100% it shows B. Intermediate positions decode a mix of their eight-value vectors.

## Architecture

```mermaid
flowchart LR
    Pad["Mouse or touch drawing"] --> Pixels["Crop, center, and reduce to 8×8"]
    Pixels --> Input["64 grayscale values normalized to 0–1"]
    Input --> Classifier["Classifier → 10 scores"]
    Input --> Encoder["Encoder → 8 latent values"]
    Encoder --> Decoder["Decoder → reconstructed 8×8 image"]
    Encoder --> Blend["Interpolate the codes of A and B"]
    Blend --> Decoder
```

The [scikit-learn Digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) contains 1,797 grayscale digit images. Each 8×8 image contains pixel values from 0 to 16. The app converts canvas strokes to this scale and divides by 16 before inference. The classifier's drawing conversion leaves extra space at the sides to bring wide strokes closer to the lab inputs.

| Model | Network | Inference |
| --- | --- | --- |
| **Digit classifier** | `64 → 128 → 64 → 10`, with a BatchNorm layer and dropout | Softmax gives one score per digit. The highest-scoring class is the prediction. |
| **Autoencoder** | `64 → 32 → 8 → 32 → 64`, with a sigmoid output | The decoder reconstructs normalized pixel intensities from the latent code. It was trained with mean squared error. |

Streamlit caches each checkpoint after loading it on the CPU. Both models run in PyTorch evaluation and inference modes.

## Evaluation

| Check | Result | What it measures |
| --- | --- | --- |
| **Lab test split** | **98.3% accuracy (177/180)** | The classifier checkpoint from epoch 29, evaluated on the held-out Digits split reproduced from the notebook. |
| **Cross-dataset drawing conversion** | **35.2% → 52.0% accuracy (703 → 1,039 of 2,000)** | The same classifier evaluated on held-out [MNIST](https://keras.io/api/datasets/mnist/) images passed through the original and updated drawing conversions. |

The cross-dataset check shows how much the input format matters. Individual browser drawings can still be misclassified. Use the 8×8 preview to see the input behind a prediction.

## Run locally

The commands below use Python **3.12** and PowerShell. Both checkpoints are included on `main`, so a fresh clone can run inference immediately after installing the dependencies.

```powershell
git clone https://github.com/amir-4/handwritten-digit-recognition.git
cd handwritten-digit-recognition
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<3"
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open [localhost:8501](http://127.0.0.1:8501). On macOS or Linux, create the environment with `python3.12 -m venv .venv` and use `.venv/bin/python` for setup and launch. The [PyTorch installation guide](https://pytorch.org/get-started/locally/) provides the CPU installation command for each platform.

### Checkpoints and training

| Checkpoint | How to reproduce it |
| --- | --- |
| [`digit_classifier.pth`](digit_classifier.pth) | Run the classifier training and checkpoint export cells in the [lab notebook](Training%20%26%20Inference%20lab%20project.ipynb). |
| [`autoencoder.pth`](autoencoder.pth) | Run the trainer below. It uses Adam and pixel-level MSE for 50 epochs on the CPU. The example writes a separate checkpoint so you can keep the included one. |

```powershell
.\.venv\Scripts\python.exe train_autoencoder.py --output autoencoder-local.pth
```

The app looks for `digit_classifier.pth` and `autoencoder.pth` next to `app.py`. To try the newly trained autoencoder, back up the included checkpoint and give the new file the expected name.

## Deploy on Streamlit Community Cloud

Choose repository `amir-4/handwritten-digit-recognition`, branch `main`, and entry point `app.py`. Select Python **3.12** to match the local setup. Streamlit installs the packages listed in [`requirements.txt`](requirements.txt) and loads the two checked-in checkpoints at runtime. [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## Project layout

| Path | Responsibility |
| --- | --- |
| [`app.py`](app.py) | App entry point, checkpoint selection, and classification view |
| [`drawing_pad/`](drawing_pad/) and [`drawing_pad.py`](drawing_pad.py) | Browser drawing canvas and Streamlit component |
| [`drawing_preprocessing.py`](drawing_preprocessing.py) | Converts canvas strokes to the 8×8 inputs used by both models |
| [`digit_model.py`](digit_model.py) | Classifier architecture, checkpoint loading, and prediction |
| [`autoencoder_model.py`](autoencoder_model.py) and [`autoencoder_ui.py`](autoencoder_ui.py) | Reconstruction, latent interpolation, and the Autoencoder tab |
| [`train_autoencoder.py`](train_autoencoder.py) | CPU training and checkpoint export |
| [`tests/`](tests/) | Preprocessing, model loading, inference, and Streamlit behavior |

Run the test suite from the repository root. It uses temporary checkpoints.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

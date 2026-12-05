# Handwritten Digit Recognition

Draw a digit from **0 to 9** and explore what two PyTorch models do with the same handwriting. This local Streamlit app grew out of the **Day 04 — Part 07** training and inference lab. You can classify a digit, see how it changes when compressed and rebuilt, and blend two drawings using the autoencoder.

## Try it

| Mode | What you do | What the app shows |
| --- | --- | --- |
| **Classify** | Draw one digit with your mouse or finger and select **Predict**. | The predicted digit, its model score, the three most likely digits, and an expandable view with all ten scores and the model's 8×8 input. |
| **Autoencoder → Reconstruct** | Draw a digit and select **Reconstruct**. | The original 8×8 input, the rebuilt image, and a difference map. Brighter purple marks larger pixel changes. The mean squared error (MSE) summarizes those changes. |
| **Autoencoder → Blend** | Draw and submit A and B, then move the slider. | The two reconstructed endpoints and the shape decoded from a mix of their eight-number representations. At 0% you see A's reconstruction. At 100% you see B's. |

For a quick demo, draw a **7** in **Classify**, recreate it in **Reconstruct**, then blend a **7** and a **0** to see what the decoder produces between them.

## How it works

```mermaid
flowchart LR
    A["Draw one digit"] --> B["Center and resize to 8×8 grayscale"]
    B --> C["Normalize 64 pixels to 0–1"]
    C --> D["Classifier → scores for 0–9"]
    C --> E["Encoder → 8 numbers"]
    E --> F["Decoder → rebuilt 8×8 image"]
```

The lab uses the [scikit-learn Digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html), which contains 1,797 grayscale digit images with pixel values from 0 to 16. The app divides pixel values by 16 before inference. In **Classify**, it centers strokes with extra space at the sides to better match the shape of the lab inputs. The notebook's test accuracy measures performance on held-out Digits samples. Drawings from a browser can look different after conversion to 8×8.

- The **classifier** uses fully connected layers of size **64 → 128 → 64 → 10**, with BatchNorm and Dropout from the lab. Softmax turns its ten outputs into scores for the digit classes.
- The **autoencoder** uses **64 → 32 → 8 → 32 → 64**. It learns to reconstruct its input by minimizing pixel-level MSE. In **Blend**, the app interpolates between the two encoded vectors before decoding the result.
- Both models run on the CPU. Streamlit caches the loaded models, and PyTorch uses evaluation and inference modes when serving results.

## Run locally

Open a terminal in the repository folder. The Windows commands below use Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<3"
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Add the model weights

The two modes load separate checkpoint files from the same folder as `app.py`. The weights are stored locally and excluded from Git.

| File | How to get it |
| --- | --- |
| `digit_classifier.pth` | Run the classifier training and checkpoint-saving sections of the [lab notebook](Training%20%26%20Inference%20lab%20project.ipynb), or copy a checkpoint you already saved from that lab. |
| `autoencoder.pth` | Run the training command below. It trains the lab's autoencoder for 50 epochs on the CPU and saves its weights next to `app.py`. |

```powershell
.\.venv\Scripts\python.exe train_autoencoder.py
```

If you already have a trained autoencoder in your notebook session, you can export it from the project folder instead:

```python
torch.save(
    {"model_state": autoencoder.state_dict(), "normalization_divisor": 16},
    "autoencoder.pth",
)
```

### Launch the app

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open [localhost:8501](http://127.0.0.1:8501) if the browser does not open automatically. Use the launch command again on later visits, and press `Ctrl+C` to stop the app.

On macOS or Linux, create the environment with `python3.12 -m venv .venv`, then use `.venv/bin/python` to install `requirements.txt`, train, and launch. For platform-specific CPU wheels, see the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Project files

| File | What it contains |
| --- | --- |
| [`app.py`](app.py) | Streamlit entry point and classification tab |
| [`drawing_pad.py`](drawing_pad.py) and [`drawing_pad/`](drawing_pad/) | Shared mouse and touch drawing component |
| [`drawing_preprocessing.py`](drawing_preprocessing.py) | Cropping, centering, and conversion to the 8×8 model input |
| [`digit_model.py`](digit_model.py) | Classifier architecture, checkpoint loading, and inference |
| [`autoencoder_model.py`](autoencoder_model.py) and [`autoencoder_ui.py`](autoencoder_ui.py) | Autoencoder, reconstruction, and the blending interface |
| [`train_autoencoder.py`](train_autoencoder.py) | Reproducible autoencoder training |
| [`tests/`](tests/) | Drawing, checkpoint, inference, and interface tests |

Run the tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests use temporary checkpoints, so you can run them before training either model.

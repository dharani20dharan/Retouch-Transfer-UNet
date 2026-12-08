# Retouch-Transfer-UNet (InRetouch Style Transfer)

An exemplar-based image retouching transfer application built with **PyTorch** and **Gradio**. Given a **Reference Before/After** image pair that demonstrates an editing style (such as color grading, tone adjustment, or exposure retouching), a **9-channel U-Net** transfers that retouching style onto a new **Target Input** image.

---

## Table of Contents

- [Overview](#overview)
- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Model Weights (`unet_9ch.pth`)](#model-weights-unet_9chpth)
- [Architecture Summary](#architecture-summary)
- [Deployment (Hugging Face Spaces)](#deployment-hugging-face-spaces)
- [Known Limitations & Future Improvements](#known-limitations--future-improvements)
- [Team & Attribution](#team--attribution)

---

## Overview

Instead of relying on fixed presets or manual sliders, **Retouch-Transfer-UNet** learns to infer the transformation between an original reference image and its retouched counterpart, then applies that transformation to an unedited target image in a single forward pass.

Key highlights:
- **9-Channel Input Formulation:** Concatenates `Reference Before` (3 channels), `Reference After` (3 channels), and `Target Input` (3 channels) along the channel dimension.
- **Encoder–Decoder U-Net:** 4 downsampling stages, a 1024-channel bottleneck, and 4 upsampling stages with skip connections (`model.py`).
- **Interactive Web UI:** Gradio interface (`app.py`) titled **InRetouch Style Transfer** for uploading images and viewing results interactively.
- **Lightweight Deployment Ready:** Configured for CPU inference out of the box for standard Hugging Face Spaces deployment.

---

## How It Works

```text
Reference Before (RGB, 256×256) ─┐
Reference After  (RGB, 256×256) ─┼─► Channel Concat (1, 9, 256, 256) ─► UNet ─► Clamp [0, 1] ─► Retouched Output (RGB, 256×256)
Target Input     (RGB, 256×256) ─┘
```

1. **Preprocessing (`app.py`):** Each uploaded PIL image (`ref_before`, `ref_after`, `target_input`) is resized to `256 × 256` and converted to a normalized `[0, 1]` tensor using `torchvision.transforms`.
2. **Channel Concatenation:** The three `(1, 3, 256, 256)` tensors are concatenated along `dim=1` to form a `(1, 9, 256, 256)` input tensor.
3. **Inference:** The 9-channel `UNet` predicts a 3-channel `(1, 3, 256, 256)` RGB output under `torch.no_grad()`.
4. **Postprocessing:** Output values are clamped to `[0, 1]` and converted back into a PIL image for display in Gradio.

For a layer-by-layer breakdown of tensor shapes and module definitions, see [`docs/README.md`](./docs/README.md).

---

## Project Structure

```text
Retouch-Transfer-UNet/
├── app.py              # Gradio web app, preprocessing, model loading, and inference pipeline
├── model.py            # PyTorch UNet and DoubleConv architecture definitions
├── requirements.txt    # Python dependencies (torch, torchvision, gradio, Pillow)
├── docs/
│   └── README.md       # Detailed architecture, tensor-shape table, and pipeline documentation
├── .gitignore          # Python, environment, and OS ignore rules
└── README.md           # Main project documentation
```

---

## Getting Started

### Prerequisites

- Python 3.8+
- `pip`

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/dharani20dharan/Retouch-Transfer-UNet.git
   cd Retouch-Transfer-UNet
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Running the App

1. Place your trained model weights file `unet_9ch.pth` in the project root directory (see [Model Weights](#model-weights-unet_9chpth) below).
2. Launch the Gradio interface:
   ```bash
   python app.py
   ```
3. Open the local URL printed in your terminal (typically `http://127.0.0.1:7860`).
4. Upload:
   - **1. Reference Before (Original)**
   - **2. Reference After (Edited)**
   - **3. Target Input (To be edited)**

---

## Model Weights (`unet_9ch.pth`)

> **Important:** The trained checkpoint `unet_9ch.pth` is **not** included in this repository.

- `app.py` looks for `MODEL_PATH = "unet_9ch.pth"` in the repository root.
- If `unet_9ch.pth` is missing, `load_model()` currently leaves `UNet(in_channels=9, out_channels=3)` with **randomly initialized weights** without raising an error, so predictions will look like random noise/artifacts until valid trained weights are supplied.
- Ensure your checkpoint contains a `state_dict` matching `UNet(in_channels=9, out_channels=3)` from `model.py`.

---

## Architecture Summary

| Component | Details |
| :--- | :--- |
| **Model Class** | `UNet(in_channels=9, out_channels=3)` (`model.py`) |
| **Building Block** | `DoubleConv`: `2 × [Conv2d(3×3, padding=1) → BatchNorm2d → ReLU]` |
| **Encoder Channels** | `9 → 64 → 128 → 256 → 512` (with `MaxPool2d(2)` between stages) |
| **Bottleneck Channels** | `512 → 1024` |
| **Decoder Channels** | `1024 → 512 → 256 → 128 → 64` (with `ConvTranspose2d(2, stride=2)` + skip connections) |
| **Output Layer** | `Conv2d(64 → 3, kernel_size=1)` |
| **Input Resolution** | `256 × 256` RGB per input image |

See [`docs/README.md`](./docs/README.md) for the complete architecture diagram and tensor shape trace.

---

## Deployment (Hugging Face Spaces)

`app.py` is configured for Hugging Face Spaces (`DEVICE = torch.device("cpu")`):
1. Create a new **Gradio** Space on Hugging Face.
2. Upload `app.py`, `model.py`, `requirements.txt`, and `unet_9ch.pth` (using Git LFS for the `.pth` weights if large).
3. Optionally add sample images and uncomment the `examples` list in `app.py` so visitors can test the app with one click.

---

## Known Limitations & Future Improvements

- **Fixed Input Resolution:** Images are resized to `256 × 256` before inference, which reduces output resolution for high-res photos.
- **CPU-Only Setting:** `DEVICE` in `app.py` is hardcoded to `torch.device("cpu")`; enabling CUDA automatically (`"cuda" if torch.cuda.is_available() else "cpu"`) speeds up local GPU inference.
- **Missing Checkpoint Warning:** Adding an explicit warning or error when `unet_9ch.pth` is absent helps avoid accidental inference on untrained weights.
- **Training Pipeline:** Training scripts, dataset preparation, and evaluation metrics are not yet included in this repository.

---

## Team & Attribution

- Original team repository: [buddavishal/Retouch-Transfer-UNet](https://github.com/buddavishal/Retouch-Transfer-UNet)
- Collaborative project work by **Dharanidharan** and team.

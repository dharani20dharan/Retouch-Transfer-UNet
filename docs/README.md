# Architecture & Technical Documentation

This document details the neural network architecture in [`model.py`](../model.py) and the inference pipeline in [`app.py`](../app.py) for **Retouch-Transfer-UNet**.

---

## 1. Model Architecture (`model.py`)

### `DoubleConv` Block

Each encoder, bottleneck, and decoder stage uses a `DoubleConv(in_channels, out_channels)` module:

```text
Input (B, C_in, H, W)
  └─► Conv2d(C_in, C_out, kernel_size=3, padding=1)
  └─► BatchNorm2d(C_out)
  └─► ReLU(inplace=True)
  └─► Conv2d(C_out, C_out, kernel_size=3, padding=1)
  └─► BatchNorm2d(C_out)
  └─► ReLU(inplace=True)
Output (B, C_out, H, W)
```

Because `kernel_size=3` and `padding=1`, spatial height `H` and width `W` are preserved across every `DoubleConv` block.

---

### `UNet(in_channels=9, out_channels=3)` Tensor Flow

For standard inference in `app.py`, the input tensor has shape `(1, 9, 256, 256)`.

| Stage | Layer(s) | Input Shape | Output Shape | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Encoder 1** | `down1` (`DoubleConv(9, 64)`) | `(B, 9, 256, 256)` | `(B, 64, 256, 256)` | Saved as skip `d1` |
| **Pool 1** | `pool1` (`MaxPool2d(2)`) | `(B, 64, 256, 256)` | `(B, 64, 128, 128)` | Spatial resolution ÷ 2 |
| **Encoder 2** | `down2` (`DoubleConv(64, 128)`) | `(B, 64, 128, 128)` | `(B, 128, 128, 128)` | Saved as skip `d2` |
| **Pool 2** | `pool2` (`MaxPool2d(2)`) | `(B, 128, 128, 128)` | `(B, 128, 64, 64)` | Spatial resolution ÷ 2 |
| **Encoder 3** | `down3` (`DoubleConv(128, 256)`) | `(B, 128, 64, 64)` | `(B, 256, 64, 64)` | Saved as skip `d3` |
| **Pool 3** | `pool3` (`MaxPool2d(2)`) | `(B, 256, 64, 64)` | `(B, 256, 32, 32)` | Spatial resolution ÷ 2 |
| **Encoder 4** | `down4` (`DoubleConv(256, 512)`) | `(B, 256, 32, 32)` | `(B, 512, 32, 32)` | Saved as skip `d4` |
| **Pool 4** | `pool4` (`MaxPool2d(2)`) | `(B, 512, 32, 32)` | `(B, 512, 16, 16)` | Spatial resolution ÷ 2 |
| **Bottleneck** | `bottleneck` (`DoubleConv(512, 1024)`) | `(B, 512, 16, 16)` | `(B, 1024, 16, 16)` | Deepest feature representation |
| **Decoder 4** | `up4` (`ConvTranspose2d(1024, 512, 2, stride=2)`) + `cat([up4, d4])` + `conv4` | `(B, 1024, 16, 16)` | `(B, 512, 32, 32)` | Concatenates to `1024` ch before `conv4` |
| **Decoder 3** | `up3` (`ConvTranspose2d(512, 256, 2, stride=2)`) + `cat([up3, d3])` + `conv3` | `(B, 512, 32, 32)` | `(B, 256, 64, 64)` | Concatenates to `512` ch before `conv3` |
| **Decoder 2** | `up2` (`ConvTranspose2d(256, 128, 2, stride=2)`) + `cat([up2, d2])` + `conv2` | `(B, 256, 64, 64)` | `(B, 128, 128, 128)` | Concatenates to `256` ch before `conv2` |
| **Decoder 1** | `up1` (`ConvTranspose2d(128, 64, 2, stride=2)`) + `cat([up1, d1])` + `conv1` | `(B, 128, 128, 128)` | `(B, 64, 256, 256)` | Concatenates to `128` ch before `conv1` |
| **Output Head** | `final` (`Conv2d(64, 3, kernel_size=1)`) | `(B, 64, 256, 256)` | `(B, 3, 256, 256)` | Raw logits; clamped to `[0, 1]` in `app.py` |

> **Note on Input Dimensions:** Because the network applies `MaxPool2d(2)` four times, input spatial height and width should be divisible by `16` (e.g., `256 × 256`) so that upsampled feature maps match skip connection dimensions exactly during `torch.cat`.

---

## 2. Inference & Gradio Pipeline (`app.py`)

### Model Initialization (`load_model`)
- Instantiates `UNet(in_channels=9, out_channels=3)`.
- Checks `os.path.exists("unet_9ch.pth")`. When present, loads weights onto `DEVICE = torch.device("cpu")` via `torch.load(MODEL_PATH, map_location=DEVICE)`.
- Calls `model.eval()` to switch `BatchNorm2d` layers to evaluation mode.

### Prediction Flow (`predict`)
1. **Validation:** Returns `None` if any of `ref_before`, `ref_after`, or `target_input` is `None`.
2. **Preprocessing (`transform`):**
   - `T.Resize((256, 256))`
   - `T.ToTensor()` (scales `uint8` `[0, 255]` PIL pixels to `float32` `[0.0, 1.0]`)
   - `.unsqueeze(0)` adds the batch dimension `(1, 3, 256, 256)`.
3. **Channel Stacking:**
   ```python
   model_input = torch.cat([ref_before_t, ref_after_t, target_input_t], dim=1)
   ```
   Channel order is strictly:
   - Channels `0..2`: `ref_before` (Original reference RGB)
   - Channels `3..5`: `ref_after` (Edited reference RGB)
   - Channels `6..8`: `target_input` (Target image RGB)
4. **Forward Pass & Postprocessing:**
   - Runs `model(model_input)` inside `with torch.no_grad():`.
   - Squeezes batch dimension, moves to CPU, clamps pixel values to `[0, 1]`, and converts back to a PIL image via `T.ToPILImage()`.

### Gradio Interface
- Uses `gr.Interface` with three `gr.Image(type="pil")` inputs and one `gr.Image(type="pil")` output.
- Launched via `demo.launch()` in `if __name__ == "__main__":`.

---

## 3. Dependencies (`requirements.txt`)

- `torch` — U-Net tensor computation and checkpoint loading
- `torchvision` — `Resize`, `ToTensor`, `ToPILImage` transforms
- `gradio` — Interactive web interface
- `Pillow` — PIL image handling


import os
import torch
import gradio as gr
from PIL import Image
import torchvision.transforms as T
from model import UNet

# 1. Configuration & Model Loading
MODEL_PATH = "unet_9ch.pth"
DEVICE = torch.device("cpu") # Force CPU for HF Spaces standard deployment

def load_model():
    model = UNet(in_channels=9, out_channels=3)
    if os.path.exists(MODEL_PATH):
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model

model = load_model()

# 2. Preprocessing Logic
transform = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor()
])

def predict(ref_before, ref_after, target_input):
    if ref_before is None or ref_after is None or target_input is None:
        return None
        
    # Convert PIL to Tensor
    ref_before_t = transform(ref_before).unsqueeze(0).to(DEVICE)
    ref_after_t = transform(ref_after).unsqueeze(0).to(DEVICE)
    target_input_t = transform(target_input).unsqueeze(0).to(DEVICE)
    
    # Concatenate (9 channels total)
    model_input = torch.cat([ref_before_t, ref_after_t, target_input_t], dim=1)
    
    # Inference
    with torch.no_grad():
        output_t = model(model_input)
    
    # Post-process back to PIL
    output_t = output_t.squeeze(0).cpu().clamp(0, 1)
    output_pil = T.ToPILImage()(output_t)
    
    return output_pil

# 3. Gradio Interface
description = """
### 9-Channel UNet Retouch Transfer
Upload a **Reference Before/After** pair to define a style, then upload your **Target Image** to apply that style.
"""

demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Image(type="pil", label="1. Reference Before (Original)"),
        gr.Image(type="pil", label="2. Reference After (Edited)"),
        gr.Image(type="pil", label="3. Target Input (To be edited)")
    ],
    outputs=gr.Image(type="pil", label="Retouched Output"),
    title="InRetouch Style Transfer",
    description=description,
    examples=[
        # You can add example paths here if you include sample images in your HF repo
        # ["sample_before.jpg", "sample_after.jpg", "sample_input.jpg"]
    ]
)

if __name__ == "__main__":
    demo.launch()

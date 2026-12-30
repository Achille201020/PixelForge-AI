# Emoji Creator AI

**Emoji Creator AI** is a PyTorch Conditional Variational Autoencoder (CVAE) trained from scratch to generate original 128x128 RGBA emojis and reaction sprites. It includes both a local Flask studio and a browser-based ONNX WebAssembly live demo.

**[Try the Live Web Demo](https://achille201020.github.io/PixelForge-AI/)**

## Features
- **Conditional Expression Generation:** Generate original emojis across 3 categories (*Happy & Love*, *Sad, Angry & Fear*, and *Surprised, Cool & Weird*).
- **Continuous Latent Blending:** Samples from an 8D latent space trained with horizontal symmetry enforcement and edge-aware gradient loss to combine facial features into brand-new expressions.
- **Post-Processing Pipeline (`postprocess.py`):** Applies binary alpha thresholding, adaptive color quantization, pure-black ink sharpening (`luminance < 105`), and median filtering for clean outlines.
- **Browser Inference (`docs/`):** Exports the PyTorch decoder to ONNX (`pixelforge_decoder.onnx`) so anyone can generate and download transparent PNG emojis directly in the browser via ONNX Runtime Web.

## Project Structure
- `dataset.py` — Downloads and preprocesses OpenMoji assets into 128x128 RGBA tensors.
- `model.py` — PyTorch Conditional VAE architecture with label embeddings and horizontal symmetry.
- `train.py` — Training loop combining L1 reconstruction loss, edge gradient loss, and KL divergence.
- `postprocess.py` — Alpha thresholding, color quantization, dark-pixel ink sharpening, and upscaling utilities.
- `app.py` — Local Flask web application for real-time inference, palette control, and PNG export.
- `export_onnx.py` — Exports the trained PyTorch decoder into a standalone ONNX model for web deployment.
- `docs/` — Static frontend hosted on GitHub Pages running the ONNX model client-side.

## How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd PixelForge-AI
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Flask web app:**
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your browser.

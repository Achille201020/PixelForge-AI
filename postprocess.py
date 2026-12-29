import torch
from PIL import Image
import numpy as np

# Palette fissa stile OpenMoji / Pixel Art (elimina le sfumature grigie/sfocate)
EMOJI_PALETTE = np.array([
    [0, 0, 0],         # Nero puro (contorni, occhi, bocca, occhiali),
    [255, 255, 0],     # Giallo principale OpenMoji,
    [255, 165, 0],     # Giallo ombra / arancio tenue,
    [255, 255, 255],   # Bianco (denti, occhi),
    [255, 0, 0],       # Rosso (cuori, linguaccia, rabbia),
    [0, 0, 255],       # Azzurro (lacrime, sudore)
    [106, 70, 47]      # Marrone scuro (dettagli)
], dtype=np.float32)

def clean_pixel_art(tensor_img, num_colors=8, alpha_threshold=140):
    img_np = ((tensor_img.detach().cpu().clamp(-1, 1) + 1.0) / 2.0 * 255.0).byte().numpy()
    img_np = np.transpose(img_np, (1, 2, 0))

    rgb = img_np[:, :, :3].astype(np.float32)
    alpha = img_np[:, :, 3]

    # 1. Soglia netta sul canale Alpha
    clean_alpha = np.where(alpha >= alpha_threshold, 255, 0).astype(np.uint8)

    # 2. Se num_colors <= 8 usa la palette netta da emoji, altrimenti quantizza
    if num_colors <= 8:
        diff = rgb[:, :, None, :] - EMOJI_PALETTE[None, None, :, :]
        dist = np.sum(diff ** 2, axis=-1)
        nearest_idx = np.argmin(dist, axis=-1)
        snapped_rgb = EMOJI_PALETTE[nearest_idx].astype(np.uint8)
    else:
        pil_rgb = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
        snapped_rgb = np.array(pil_rgb.quantize(colors=num_colors, method=Image.Quantize.MEDIANCUT).convert("RGB"))

    final_np = np.dstack((snapped_rgb, clean_alpha))
    return Image.fromarray(final_np, mode="RGBA")

def save_clean_grid(tensor_batch, save_path, nrow=4, num_colors=8, scale=1):
    cleaned = [clean_pixel_art(img, num_colors=num_colors) for img in tensor_batch]
    size = cleaned[0].width
    cols = nrow
    rows = (len(cleaned) + cols - 1) // cols

    grid = Image.new("RGBA", (cols * size, rows * size), (0, 0, 0, 0))
    for idx, sprite in enumerate(cleaned):
        r, c = divmod(idx, cols)
        grid.paste(sprite, (c * size, r * size))

    if scale > 1:
        grid = grid.resize((grid.width * scale, grid.height * scale), Image.Resampling.NEAREST)

    grid.save(save_path)

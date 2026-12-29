import torch
from PIL import Image
import numpy as np

def clean_pixel_art(tensor_img, num_colors=16, alpha_threshold=128):
    img_np = ((tensor_img.detach().cpu().clamp(-1, 1) + 1.0) / 2.0 * 255.0).byte().numpy()
    img_np = np.transpose(img_np, (1, 2, 0))

    rgb = Image.fromarray(img_np[:, :, :3], mode="RGB")
    alpha = img_np[:, :, 3]

    clean_alpha = np.where(alpha >= alpha_threshold, 255, 0).astype(np.uint8)
    quantized_rgb = rgb.quantize(colors=num_colors, method=Image.Quantize.MEDIANCUT).convert("RGB")

    final_np = np.dstack((np.array(quantized_rgb), clean_alpha))
    return Image.fromarray(final_np, mode="RGBA")

def save_clean_grid(tensor_batch, save_path, nrow=4, num_colors=16, scale=2):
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

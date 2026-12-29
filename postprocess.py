import torch
from PIL import Image, ImageFilter
import numpy as np

EMOJI_PALETTE = np.array([
    (0, 0, 0),          # Nero puro (contorni, occhi, pupille)
    (63, 63, 63),       # Grigio antracite (montature occhiali, ombre scure)
    (155, 155, 154),    # Grigio medio (lenti, fumo, denti)
    (208, 207, 206),    # Grigio chiaro (riflessi, nuvolette)
    (255, 255, 255),    # Bianco puro (sclera occhi, denti, riflessi)
    (252, 234, 43),     # Giallo oro principale OpenMoji
    (241, 179, 28),     # Giallo ambra / ombra OpenMoji
    (244, 170, 65),     # Arancione caldo (guance, rossore, caldo)
    (234, 90, 71),      # Rosso corallo OpenMoji (cuori, linguaccia, rabbia)
    (210, 47, 39),      # Rosso scuro (interno bocca, cuori scuri)
    (255, 167, 192),    # Rosa chiaro (lingua, guance timide)
    (146, 211, 245),    # Azzurro chiaro OpenMoji (lacrime, sudore, ghiaccio)
    (97, 178, 228),     # Azzurro medio (lacrime intense)
    (165, 121, 57),     # Marrone chiaro (cappello cowboy, dettagli)
    (106, 70, 47)       # Marrone scuro (sopracciglia, bocca interna)
], dtype=np.float32)


def clean_pixel_art(tensor_img, num_colors=8, alpha_threshold=140):
    img_np = ((tensor_img.detach().cpu().clamp(-1, 1) + 1.0) / 2.0 * 255.0).byte().numpy()
    img_np = np.transpose(img_np, (1, 2, 0))

    rgb = img_np[:, :, :3].astype(np.float32)
    alpha = img_np[:, :, 3]

    # 1. Soglia netta sul canale Alpha
    clean_alpha = np.where(alpha >= alpha_threshold, 255, 0).astype(np.uint8)

    # 2. Rinforza i tratti scuri (contorni, occhi e bocche sottili) prima della palette
    luminance = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    dark_mask = luminance < 145
    rgb[dark_mask] = rgb[dark_mask] * 0.45

    if num_colors <= 16:
        diff = rgb[:, :, None, :] - EMOJI_PALETTE[None, None, :, :]
        dist = np.sum(diff ** 2, axis=-1)
        nearest_idx = np.argmin(dist, axis=-1)
        snapped_rgb = EMOJI_PALETTE[nearest_idx].astype(np.uint8)
    else:
        pil_rgb = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
        snapped_rgb = np.array(pil_rgb.quantize(colors=num_colors, method=Image.Quantize.MEDIANCUT).convert("RGB"))

    final_np = np.dstack((snapped_rgb, clean_alpha))
    result = Image.fromarray(final_np, mode="RGBA")

    # Rimuove i singoli pixel isolati mantenendo nitidi occhi e bocca
    return result.filter(ImageFilter.MedianFilter(size=3))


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

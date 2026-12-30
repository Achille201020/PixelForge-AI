import torch
from PIL import Image, ImageFilter
import numpy as np

def clean_pixel_art(tensor_img, num_colors=32, alpha_threshold=128, output_size=128, smooth_upscale=True):
    # Converte il tensore [-1, 1] in array RGBA [0, 255]
    img_np = ((tensor_img.detach().cpu().clamp(-1, 1) + 1.0) / 2.0 * 255.0).byte().numpy()
    img_np = np.transpose(img_np, (1, 2, 0))
    img = Image.fromarray(img_np, mode="RGBA")

    # Ridimensiona alla dimensione richiesta se diversa da quella nativa
    if output_size and output_size != img.width:
        resample_mode = Image.Resampling.BICUBIC if smooth_upscale else Image.Resampling.NEAREST
        img = img.resize((output_size, output_size), resample_mode)

    # Se num_colors == 0, restituisce l'output grezzo diretto della rete
    if num_colors == 0:
        return img

    arr = np.array(img, dtype=np.float32)
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]

    # 1. Soglia netta sul canale Alpha (via tutti gli aloni semi-trasparenti)
    clean_alpha = np.where(alpha >= alpha_threshold, 255, 0).astype(np.uint8)

    # 2. Quantizzazione colori adattiva per rendere piene le superfici (giallo, rosso, azzurro)
    pil_rgb = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
    quantized_rgb = np.array(pil_rgb.quantize(colors=num_colors, method=Image.Quantize.MEDIANCUT).convert("RGB"))

    # 3. Trasforma tutti i colori scuri in NERO PURO (0, 0, 0) per alta definizione su occhi e contorni
    # Usiamo una soglia calibrata (luminanza < 105) per colpire solo i tratti scuri ed evitare puntini sulle guance
    luminance = (
        0.299 * quantized_rgb[:, :, 0].astype(np.float32) +
        0.587 * quantized_rgb[:, :, 1].astype(np.float32) +
        0.114 * quantized_rgb[:, :, 2].astype(np.float32)
    )
    dark_mask = luminance < 105
    quantized_rgb[dark_mask] = [0, 0, 0]

    final_np = np.dstack((quantized_rgb, clean_alpha))
    result = Image.fromarray(final_np, mode="RGBA")

    # 4. Filtro mediano leggero per lisciare i pixel isolati mantenendo nitidi i bordi neri
    return result.filter(ImageFilter.MedianFilter(size=3))

def save_clean_grid(tensor_batch, save_path, nrow=4, num_colors=32, scale=1, output_size=128):
    cleaned = [clean_pixel_art(img, num_colors=num_colors, output_size=output_size) for img in tensor_batch]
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

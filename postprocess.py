import torch
from PIL import Image
import numpy as np

def clean_pixel_art(tensor_img, num_colors=16, alpha_threshold=128):
    """
    Converte un tensore PyTorch (4, 32, 32) con valori in [-1, 1]
    in un'immagine PIL RGBA 32x32 nitida da vera pixel art:
    1. Trasparenza binaria (0 o 255, zero aloni sfumati)
    2. Riduzione colori (quantizzazione) a una palette limitata
    """
    # Porta i valori da [-1, 1] a [0, 255]
    img_np = ((tensor_img.detach().cpu().clamp(-1, 1) + 1.0) / 2.0 * 255.0).byte().numpy()
    # Sposta i canali da (4, 32, 32) a (32, 32, 4)
    img_np = np.transpose(img_np, (1, 2, 0))

    rgb = Image.fromarray(img_np[:, :, :3], mode="RGB")
    alpha = img_np[:, :, 3]

    # 1. Soglia netta sul canale Alpha (via tutti i pixel semi-trasparenti)
    clean_alpha = np.where(alpha >= alpha_threshold, 255, 0).astype(np.uint8)

    # 2. Riduce i colori RGB a una palette netta (es. 16 colori) senza sfumature
    quantized_rgb = rgb.quantize(colors=num_colors, method=Image.Quantize.MEDIANCUT).convert("RGB")

    # Ricombina RGB quantizzato + Alpha binario
    final_np = np.dstack((np.array(quantized_rgb), clean_alpha))
    return Image.fromarray(final_np, mode="RGBA")

def save_clean_grid(tensor_batch, save_path, nrow=4, num_colors=16, scale=4):
    """
    Pulisce un batch di immagini e le salva in una griglia ingrandita
    (con Nearest Neighbor) per ispezionare bene i pixel.
    """
    cleaned = [clean_pixel_art(img, num_colors=num_colors) for img in tensor_batch]
    cols = nrow
    rows = (len(cleaned) + cols - 1) // cols

    grid = Image.new("RGBA", (cols * 32, rows * 32), (0, 0, 0, 0))
    for idx, sprite in enumerate(cleaned):
        r, c = divmod(idx, cols)
        grid.paste(sprite, (c * 32, r * 32))

    # Ingrandisce la griglia senza sfocare (Nearest Neighbor) per vederla bene
    if scale > 1:
        grid = grid.resize((grid.width * scale, grid.height * scale), Image.Resampling.NEAREST)

    grid.save(save_path)

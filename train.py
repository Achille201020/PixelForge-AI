import os
import shutil
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import EmojiDataset, prepare_emoji_dataset
from model import ConditionalVAE
from postprocess import save_clean_grid

EPOCHS = 400
BATCH_SIZE = 32
LATENT_DIM = 16
NUM_CLASSES = 4
LR = 0.001

def train():
    prepare_emoji_dataset()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Addestramento Generatore Emoji avviato su: {device}")

    os.makedirs("samples", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    drive_dir = "/content/drive/MyDrive/PixelForge_Results"
    use_drive = os.path.exists("/content/drive/MyDrive")
    if use_drive:
        os.makedirs(drive_dir, exist_ok=True)

    dataset = EmojiDataset("data/sprites")
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = ConditionalVAE(latent_dim=LATENT_DIM, num_classes=NUM_CLASSES).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    fixed_z = torch.randn(16, LATENT_DIM, device=device) * 0.75
    fixed_labels = torch.tensor([0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3], dtype=torch.long, device=device)

    for epoch in range(1, EPOCHS + 1):
        total_loss = 0.0
        for imgs, labels in dataloader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()

            recon, mu, logvar = model(imgs, labels)
            recon_loss = nn.functional.l1_loss(recon, imgs, reduction="mean")
            kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + 0.0015 * kl_loss

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if epoch % 50 == 0 or epoch == 1:
            avg_loss = total_loss / len(dataloader)
            print(f"Epoca [{epoch}/{EPOCHS}] | Loss: {avg_loss:.4f}")
            with torch.no_grad():
                samples = model.decode(fixed_z, fixed_labels)
                out_img = f"samples/emoji_epoch_{epoch:03d}.png"
                save_clean_grid(samples, out_img, nrow=4, num_colors=16, scale=4)
                if use_drive:
                    shutil.copy(out_img, drive_dir)

    model_path = "checkpoints/pixelforge_emoji.pth"
    torch.save(model.state_dict(), model_path)
    if use_drive:
        shutil.copy(model_path, drive_dir)
    print(f"Fatto! Modello salvato in {model_path}")

if __name__ == "__main__":
    train()

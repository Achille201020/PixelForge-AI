import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.utils as vutils

from dataset import PixelSpriteDataset
from model import Generator, Discriminator, weights_init

# Iperparametri principali
EPOCHS = 400
BATCH_SIZE = 32
LATENT_DIM = 100
LR = 0.0002
BETA1 = 0.5

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Addestramento avviato su: {device}")

    os.makedirs("samples", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    # 1. Caricamento Dataset
    dataset = PixelSpriteDataset("data/sprites")
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    # 2. Inizializzazione Reti
    gen = Generator(latent_dim=LATENT_DIM, channels=4).to(device)
    disc = Discriminator(channels=4).to(device)
    gen.apply(weights_init)
    disc.apply(weights_init)

    criterion = nn.BCELoss()
    opt_gen = optim.Adam(gen.parameters(), lr=LR, betas=(BETA1, 0.999))
    opt_disc = optim.Adam(disc.parameters(), lr=LR, betas=(BETA1, 0.999))

    # Rumore fisso per vedere i progressi sugli stessi 16 sprite epoca dopo epoca
    fixed_noise = torch.randn(16, LATENT_DIM, 1, 1, device=device)

    for epoch in range(1, EPOCHS + 1):
        for real_imgs in dataloader:
            real_imgs = real_imgs.to(device)
            b_size = real_imgs.size(0)

            # --- 1. Addestra il Discriminator ---
            disc.zero_grad()
            # Label smoothing (0.9 invece di 1.0) per stabilizzare il training
            real_labels = torch.full((b_size, 1), 0.9, device=device)
            fake_labels = torch.zeros((b_size, 1), device=device)

            output_real = disc(real_imgs)
            loss_disc_real = criterion(output_real, real_labels)

            noise = torch.randn(b_size, LATENT_DIM, 1, 1, device=device)
            fake_imgs = gen(noise)
            output_fake = disc(fake_imgs.detach())
            loss_disc_fake = criterion(output_fake, fake_labels)

            loss_disc = loss_disc_real + loss_disc_fake
            loss_disc.backward()
            opt_disc.step()

            # --- 2. Addestra il Generator ---
            gen.zero_grad()
            # Il Generator vuole che il Discriminator creda siano veri (1.0)
            target_labels = torch.ones((b_size, 1), device=device)
            output_gen = disc(fake_imgs)
            loss_gen = criterion(output_gen, target_labels)

            loss_gen.backward()
            opt_gen.step()

        # Stampa stato e salva anteprima ogni 25 epoche
        if epoch % 25 == 0 or epoch == 1:
            print(f"Epoca [{epoch}/{EPOCHS}] | Loss D: {loss_disc.item():.4f} | Loss G: {loss_gen.item():.4f}")
            with torch.no_grad():
                preview = gen(fixed_noise).detach().cpu()
                vutils.save_image(preview, f"samples/epoch_{epoch:03d}.png", nrow=4, normalize=True)

    # Salva i pesi finali della rete addestrata
    torch.save(gen.state_dict(), "checkpoints/pixelforge_gen.pth")
    print("Addestramento completato! Modello salvato in checkpoints/pixelforge_gen.pth")

if __name__ == "__main__":
    train()

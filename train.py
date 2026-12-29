import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import ConditionalSpriteDataset
from model import ConditionalGenerator, ConditionalDiscriminator, weights_init
from postprocess import save_clean_grid

EPOCHS = 300
BATCH_SIZE = 32
LATENT_DIM = 100
NUM_CLASSES = 4
LR_GEN = 0.0002
LR_DISC = 0.00005
BETA1 = 0.5

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Addestramento Conditional GAN avviato su: {device}")

    os.makedirs("samples", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    dataset = ConditionalSpriteDataset("data/sprites")
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    gen = ConditionalGenerator(latent_dim=LATENT_DIM, num_classes=NUM_CLASSES).to(device)
    disc = ConditionalDiscriminator(num_classes=NUM_CLASSES).to(device)
    gen.apply(weights_init)
    disc.apply(weights_init)

    criterion = nn.BCELoss()
    opt_gen = optim.Adam(gen.parameters(), lr=LR_GEN, betas=(BETA1, 0.999))
    opt_disc = optim.Adam(disc.parameters(), lr=LR_DISC, betas=(BETA1, 0.999))

    fixed_noise = torch.randn(16, LATENT_DIM, 1, 1, device=device)
    fixed_labels = torch.tensor([0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3], dtype=torch.long, device=device)

    for epoch in range(1, EPOCHS + 1):
        noise_factor = max(0.0, 0.08 * (1 - epoch / EPOCHS))

        for real_imgs, real_classes in dataloader:
            real_imgs = real_imgs.to(device)
            real_classes = real_classes.to(device)
            b_size = real_imgs.size(0)

            # --- 1. Addestra Discriminator ---
            disc.zero_grad()
            real_targets = torch.full((b_size, 1), 0.9, device=device)
            fake_targets = torch.zeros((b_size, 1), device=device)

            noisy_real = real_imgs + noise_factor * torch.randn_like(real_imgs)
            out_real = disc(noisy_real, real_classes)
            loss_d_real = criterion(out_real, real_targets)

            noise = torch.randn(b_size, LATENT_DIM, 1, 1, device=device)
            fake_classes = torch.randint(0, NUM_CLASSES, (b_size,), device=device)
            fake_imgs = gen(noise, fake_classes)

            noisy_fake = fake_imgs.detach() + noise_factor * torch.randn_like(fake_imgs)
            out_fake = disc(noisy_fake, fake_classes)
            loss_d_fake = criterion(out_fake, fake_targets)

            loss_disc = loss_d_real + loss_d_fake
            loss_disc.backward()
            opt_disc.step()

            # --- 2. Addestra Generator ---
            gen.zero_grad()
            target_ones = torch.ones((b_size, 1), device=device)
            out_gen = disc(fake_imgs, fake_classes)
            loss_gen = criterion(out_gen, target_ones)

            loss_gen.backward()
            opt_gen.step()

        if epoch % 50 == 0 or epoch == 1:
            print(f"Epoca [{epoch}/{EPOCHS}] | Loss D: {loss_disc.item():.4f} | Loss G: {loss_gen.item():.4f}")
            with torch.no_grad():
                preview = gen(fixed_noise, fixed_labels).detach().cpu()
                save_clean_grid(preview, f"samples/cgan_clean_epoch_{epoch:03d}.png", nrow=4, num_colors=16, scale=4)

    torch.save(gen.state_dict(), "checkpoints/pixelforge_cgan.pth")
    print("Fatto! Modello salvato in checkpoints/pixelforge_cgan.pth")

if __name__ == "__main__":
    train()

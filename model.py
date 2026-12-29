import torch
import torch.nn as nn

class ConditionalVAE(nn.Module):
    def __init__(self, latent_dim=8, num_classes=3, enforce_symmetry=True):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.enforce_symmetry = enforce_symmetry
        self.label_emb = nn.Embedding(num_classes, 128 * 128)

        # Encoder: (4 + 1) x 128 x 128 -> 4 x 4
        self.encoder = nn.Sequential(
            nn.Conv2d(5, 16, 4, stride=2, padding=1),     # 64x64
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(16, 32, 4, stride=2, padding=1),    # 32x32
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),    # 16x16
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),   # 8x8
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),  # 4x4
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten()
        )
        self.fc_mu = nn.Linear(256 * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(256 * 4 * 4, latent_dim)

        # Decoder: latent_dim -> 4 x 128 x 128
        self.decoder_input = nn.Linear(latent_dim + num_classes, 256 * 4 * 4)
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (256, 4, 4)),
            nn.Upsample(scale_factor=2, mode="nearest"), # 8x8
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode="nearest"), # 16x16
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode="nearest"), # 32x32
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode="nearest"), # 64x64
            nn.Conv2d(32, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode="nearest"), # 128x128
            nn.Conv2d(16, 4, 3, padding=1),
            nn.Tanh()
        )

    def encode(self, x, labels):
        c = self.label_emb(labels).view(-1, 1, 128, 128)
        h = self.encoder(torch.cat([x, c], dim=1))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, labels):
        one_hot = torch.nn.functional.one_hot(labels, num_classes=self.num_classes).float()
        h = self.decoder_input(torch.cat([z, one_hot], dim=1))
        out = self.decoder(h)
        if self.enforce_symmetry:
            out = 0.5 * (out + torch.flip(out, dims=[3]))
        return out

    def forward(self, x, labels):
        mu, logvar = self.encode(x, labels)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, labels), mu, logvar

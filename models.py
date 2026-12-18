"""Image loading and convolutional models for 32 × 32 RGB sprites."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

LATENT_DIM = 32


def load_images(root: Path):
    with (root / "data/split.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    images = []
    for row in rows:
        with Image.open(root / row["path"]) as img:
            rgb = np.asarray(img.convert("RGB"))
            if rgb.shape != (32, 32, 3):
                raise ValueError(f"Unexpected image shape at {row['path']}")
            images.append(rgb)
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float()
    return rows, x.div_(127.5).sub_(1)


def down(in_ch, out_ch, normalize=True):
    layers = [nn.Conv2d(in_ch, out_ch, 4, 2, 1, bias=not normalize)]
    if normalize:
        layers.append(nn.BatchNorm2d(out_ch))
    return nn.Sequential(*layers, nn.LeakyReLU(0.2, inplace=True))


def up(in_ch, out_ch):
    return nn.Sequential(nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1, bias=False),
                         nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(LATENT_DIM, 96, 4, 1, 0, bias=False),
            nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            up(96, 48), up(48, 24),
            nn.ConvTranspose2d(24, 3, 4, 2, 1), nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z[:, :, None, None].contiguous(memory_format=torch.channels_last))


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(down(3, 24), down(24, 48), down(48, 96), nn.Flatten())
        self.mu = nn.Linear(96 * 4 * 4, LATENT_DIM)
        self.logvar = nn.Linear(96 * 4 * 4, LATENT_DIM)
        self.decoder = Generator()

    def encode(self, x):
        h = self.encoder(x)
        return self.mu(h), self.logvar(h)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x, eps=None):
        mu, logvar = self.encode(x)
        if eps is None:
            eps = torch.randn_like(mu)
        return self.decode(mu + eps * (0.5 * logvar).exp()), mu, logvar


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(down(3, 24, normalize=False), down(24, 48),
                                 down(48, 96), nn.Conv2d(96, 1, 4))

    def forward(self, x):
        return self.net(x).flatten()


def initialize_dcgan(layer):
    if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(layer.weight, 0, 0.02)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)
    elif isinstance(layer, nn.BatchNorm2d):
        nn.init.normal_(layer.weight, 1, 0.02)
        nn.init.zeros_(layer.bias)

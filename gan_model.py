import torch
import torch.nn as nn


# -----------------------------
# Generator
# Input: random noise vector z
# Output: 1 x 32 x 32 x 32 voxel grid
# -----------------------------
class Generator(nn.Module):
    def __init__(self, latent_dim=100):
        super(Generator, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(True),

            nn.Linear(256, 512),
            nn.ReLU(True),

            nn.Linear(512, 1024),
            nn.ReLU(True),

            nn.Linear(1024, 32 * 32 * 32),
            nn.Sigmoid()
        )

    def forward(self, z):
        out = self.net(z)
        out = out.view(-1, 1, 32, 32, 32)
        return out


# -----------------------------
# Discriminator
# Input: 1 x 32 x 32 x 32 voxel grid
# Output: probability real/fake
# -----------------------------
class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(32 * 32 * 32, 1024),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = x.view(-1, 32 * 32 * 32)
        out = self.net(x)
        return out
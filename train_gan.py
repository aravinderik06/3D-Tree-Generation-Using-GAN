import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from gan_model import Generator, Discriminator


# -----------------------------
# Config
# -----------------------------
DATASET_DIR = "dataset"
GEN_PATH = "generator.pth"
DIS_PATH = "discriminator.pth"

BATCH_SIZE = 16
EPOCHS = 500
LR = 0.0002
LATENT_DIM = 100


# -----------------------------
# Dataset
# -----------------------------
class VoxelDataset(Dataset):
    def __init__(self, folder):
        self.files = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.endswith(".npy")
        ]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        voxel = np.load(self.files[idx]).astype(np.float32)
        voxel = np.expand_dims(voxel, axis=0)  # [1, 32, 32, 32]
        return torch.tensor(voxel)


# -----------------------------
# Setup
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = VoxelDataset(DATASET_DIR)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

G = Generator(LATENT_DIM).to(device)
D = Discriminator().to(device)

criterion = nn.BCELoss()

optimizer_G = torch.optim.Adam(G.parameters(), lr=LR, betas=(0.5, 0.999))
optimizer_D = torch.optim.Adam(D.parameters(), lr=LR, betas=(0.5, 0.999))

print("Dataset size:", len(dataset))
print("Device:", device)


# -----------------------------
# Training
# -----------------------------
for epoch in range(EPOCHS):
    G.train()
    D.train()

    total_g_loss = 0.0
    total_d_loss = 0.0

    for real_voxels in dataloader:
        real_voxels = real_voxels.to(device)
        batch_size = real_voxels.size(0)

        real_labels = torch.ones(batch_size, 1, device=device)
        fake_labels = torch.zeros(batch_size, 1, device=device)

        # ---------------------
        # Train Discriminator
        # ---------------------
        optimizer_D.zero_grad()

        real_output = D(real_voxels)
        real_loss = criterion(real_output, real_labels)

        noise = torch.randn(batch_size, LATENT_DIM, device=device)
        fake_voxels = G(noise).detach()

        fake_output = D(fake_voxels)
        fake_loss = criterion(fake_output, fake_labels)

        d_loss = real_loss + fake_loss
        d_loss.backward()
        optimizer_D.step()

        # ---------------------
        # Train Generator
        # ---------------------
        optimizer_G.zero_grad()

        noise = torch.randn(batch_size, LATENT_DIM, device=device)
        generated_voxels = G(noise)
        output = D(generated_voxels)

        g_loss = criterion(output, real_labels)
        g_loss.backward()
        optimizer_G.step()

        total_d_loss += d_loss.item()
        total_g_loss += g_loss.item()

    avg_d_loss = total_d_loss / len(dataloader)
    avg_g_loss = total_g_loss / len(dataloader)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"D Loss: {avg_d_loss:.6f} | G Loss: {avg_g_loss:.6f}"
    )


# -----------------------------
# Save models
# -----------------------------
torch.save(G.state_dict(), GEN_PATH)
torch.save(D.state_dict(), DIS_PATH)

print(f"Generator saved to {GEN_PATH}")
print(f"Discriminator saved to {DIS_PATH}")
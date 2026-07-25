import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from autoencoder import VoxelAutoencoder


# -----------------------------
# Config
# -----------------------------
DATASET_DIR = "dataset"
CHECKPOINT_PATH = "autoencoder.pth"
BATCH_SIZE = 16
EPOCHS = 50
LR = 0.001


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
        voxel = np.expand_dims(voxel, axis=0)  # add channel dim
        return torch.tensor(voxel)


# -----------------------------
# Setup
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = VoxelDataset(DATASET_DIR)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

model = VoxelAutoencoder().to(device)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

print("Dataset size:", len(dataset))
print("Device:", device)


# -----------------------------
# Training
# -----------------------------
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for batch in dataloader:
        batch = batch.to(device)

        output = model(batch)
        loss = criterion(output, batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {avg_loss:.6f}")


# -----------------------------
# Save model
# -----------------------------
torch.save(model.state_dict(), CHECKPOINT_PATH)
print(f"Autoencoder saved to {CHECKPOINT_PATH}")
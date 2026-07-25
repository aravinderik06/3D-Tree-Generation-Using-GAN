# test_autoencoder.py

import torch
from autoencoder import VoxelAutoencoder

device = "cuda" if torch.cuda.is_available() else "cpu"

model = VoxelAutoencoder(latent_dim=128).to(device)

x = torch.randn(2, 1, 32, 32, 32).to(device)
recon, z = model(x)

print("Input shape   :", x.shape)
print("Latent shape  :", z.shape)
print("Output shape  :", recon.shape)
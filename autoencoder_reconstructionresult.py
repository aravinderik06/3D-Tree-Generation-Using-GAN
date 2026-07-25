import os
import numpy as np
import torch

from autoencoder import VoxelAutoencoder

DATASET_DIR = "dataset"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = VoxelAutoencoder().to(device)
model.load_state_dict(torch.load("autoencoder.pth", map_location=device))
model.eval()

files = [f for f in os.listdir(DATASET_DIR) if f.endswith(".npy")]

accuracies = []

for file in files[:100]:

    voxel = np.load(os.path.join(DATASET_DIR, file)).astype(np.float32)

    x = voxel[np.newaxis, np.newaxis, ...]

    x = torch.tensor(x).to(device)

    with torch.no_grad():
        recon = model(x)

    recon = recon.cpu().numpy()[0,0]

    recon = (recon > 0.5)

    accuracy = np.mean(recon == voxel)

    accuracies.append(accuracy)

print("Average Accuracy:", np.mean(accuracies))
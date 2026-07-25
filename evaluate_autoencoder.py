import os
import numpy as np
import torch

from autoencoder import VoxelAutoencoder

DATASET_DIR = "dataset"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = VoxelAutoencoder().to(device)
model.load_state_dict(torch.load("autoencoder.pth", map_location=device))
model.eval()

files = [f for f in os.listdir(DATASET_DIR) if f.endswith(".npy")]

accuracies = []
ious = []

for file in files[:100]:

    voxel = np.load(
        os.path.join(DATASET_DIR, file)
    ).astype(np.float32)

    x = voxel[np.newaxis, np.newaxis, ...]

    x = torch.tensor(x).to(device)

    with torch.no_grad():
        recon = model(x)

    recon = recon.cpu().numpy()[0, 0]

    recon = (recon > 0.5)

    voxel_bool = voxel > 0.5

    # Accuracy
    accuracy = np.mean(recon == voxel_bool)
    accuracies.append(accuracy)

    # IoU
    intersection = np.logical_and(
        recon,
        voxel_bool
    ).sum()

    union = np.logical_or(
        recon,
        voxel_bool
    ).sum()

    if union > 0:
        iou = intersection / union
    else:
        iou = 0

    ious.append(iou)

print("\n===== Evaluation Results =====")
print(f"Average Accuracy : {np.mean(accuracies):.4f}")
print(f"Average IoU      : {np.mean(ious):.4f}")
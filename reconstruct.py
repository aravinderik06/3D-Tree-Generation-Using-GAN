import os
import random
import numpy as np
import matplotlib.pyplot as plt
import torch

from autoencoder import VoxelAutoencoder

DATASET_DIR = "dataset"
MODEL_PATH = "autoencoder.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = VoxelAutoencoder().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

files = [f for f in os.listdir(DATASET_DIR) if f.endswith(".npy")]
file_name = random.choice(files)

tree = np.load(os.path.join(DATASET_DIR, file_name)).astype(np.float32)
print("Loaded:", file_name)

tree_input = np.expand_dims(tree, axis=0)
tree_input = np.expand_dims(tree_input, axis=0)
tree_tensor = torch.tensor(tree_input).to(device)

with torch.no_grad():
    reconstructed = model(tree_tensor)

reconstructed = reconstructed.cpu().numpy()[0, 0]
reconstructed = reconstructed > 0.2

fig = plt.figure(figsize=(18, 8))

ax1 = fig.add_subplot(121, projection='3d')
ax1.voxels(tree > 0.5, facecolors='#228B22', edgecolor='black')
ax1.set_title("Original Tree", pad=20, fontsize=14)
ax1.set_xlabel("X", labelpad=10)
ax1.set_ylabel("Y", labelpad=10)
ax1.set_zlabel("Z", labelpad=10)
ax1.set_xlim(0, 32)
ax1.set_ylim(0, 32)
ax1.set_zlim(0, 32)
ax1.set_box_aspect((1, 1, 1))
ax1.view_init(elev=25, azim=45)

ax2 = fig.add_subplot(122, projection='3d')
ax2.voxels(reconstructed, facecolors='#32CD32', edgecolor='black')
ax2.set_title("Reconstructed Tree", pad=20, fontsize=14)
ax2.set_xlabel("X", labelpad=10)
ax2.set_ylabel("Y", labelpad=10)
ax2.set_zlabel("Z", labelpad=10)
ax2.set_xlim(0, 32)
ax2.set_ylim(0, 32)
ax2.set_zlim(0, 32)
ax2.set_box_aspect((1, 1, 1))
ax2.view_init(elev=25, azim=45)

plt.subplots_adjust(top=0.88, wspace=0.15)
plt.show()
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from gan_model import Generator


# -----------------------------
# Config
# -----------------------------
LATENT_DIM = 100
MODEL_PATH = "generator.pth"

FOREST_SIZE = 120
NUM_TREES = 12

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------
# Load Generator
# -----------------------------
G = Generator(LATENT_DIM).to(device)

G.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)

G.eval()


# -----------------------------
# Empty Forest Grid
# -----------------------------
forest = np.zeros(
    (FOREST_SIZE, FOREST_SIZE, FOREST_SIZE),
    dtype=np.uint8
)


# -----------------------------
# Generate Trees
# -----------------------------
for i in range(NUM_TREES):

    noise = torch.randn(1, LATENT_DIM).to(device)

    with torch.no_grad():
        tree = G(noise).cpu().numpy()[0, 0]

    # Threshold
    tree = (tree > 0.5).astype(np.uint8)

    # Random placement
    x = np.random.randint(0, FOREST_SIZE - 32)
    y = np.random.randint(0, FOREST_SIZE - 32)
    z = 0

    # Merge tree into forest
    forest[
        x:x+32,
        y:y+32,
        z:z+32
    ] = np.maximum(
        forest[
            x:x+32,
            y:y+32,
            z:z+32
        ],
        tree
    )

    print(f"Placed tree {i+1}/{NUM_TREES}")


# -----------------------------
# Visualization
# -----------------------------
voxels = forest > 0

fig = plt.figure(figsize=(12, 12))

ax = fig.add_subplot(111, projection='3d')

ax.voxels(
    voxels,
    facecolors='#228B22',
    edgecolor='black'
)

ax.set_title("GAN Generated Procedural Forest")

ax.set_xlabel("X Axis")
ax.set_ylabel("Y Axis")
ax.set_zlabel("Z Axis")

ax.view_init(elev=25, azim=45)

plt.tight_layout()
plt.show()
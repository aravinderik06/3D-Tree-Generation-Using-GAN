import torch
import numpy as np
import matplotlib.pyplot as plt

from gan_model import Generator

# -----------------------------
# Config
# -----------------------------
LATENT_DIM = 100
MODEL_PATH = "generator.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Load generator
# -----------------------------
G = Generator(LATENT_DIM).to(device)
G.load_state_dict(torch.load(MODEL_PATH, map_location=device))
G.eval()

# -----------------------------
# Generate one tree
# -----------------------------
noise = torch.randn(1, LATENT_DIM).to(device)

with torch.no_grad():
    generated_tree = G(noise).cpu().numpy()[0, 0]

# Threshold to binary voxels
generated_tree = generated_tree > 0.5

print("Generated tree shape:", generated_tree.shape)
print("Non-zero voxels:", np.sum(generated_tree))

# -----------------------------
# Visualize
# -----------------------------
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection='3d')

ax.voxels(
    generated_tree,
    facecolors='#228B22',
    edgecolor='black'
)

ax.set_xlabel("X Axis")
ax.set_ylabel("Y Axis")
ax.set_zlabel("Z Axis")
ax.set_title("GAN Generated 3D Tree")
ax.view_init(elev=25, azim=45)

plt.tight_layout()
plt.show()
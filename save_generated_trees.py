import os
import torch
import numpy as np

from gan_model import Generator


# -----------------------------
# Config
# -----------------------------
LATENT_DIM = 100
MODEL_PATH = "generator.pth"

NUM_TREES = 10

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
# Create Output Folder
# -----------------------------
os.makedirs("gan_generated_trees", exist_ok=True)


# -----------------------------
# Generate Trees
# -----------------------------
for i in range(NUM_TREES):

    noise = torch.randn(1, LATENT_DIM).to(device)

    with torch.no_grad():
        generated_tree = G(noise).cpu().numpy()[0, 0]

    generated_tree = (
        generated_tree > 0.5
    ).astype(np.float32)

    np.save(
        f"gan_generated_trees/gan_tree_{i}.npy",
        generated_tree
    )

    print(f"Saved tree {i+1}/{NUM_TREES}")


print("\nAll GAN trees saved.")
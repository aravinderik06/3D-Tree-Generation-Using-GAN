import os
import numpy as np
from skimage import measure
import trimesh

# -----------------------------
# Config
# -----------------------------
INPUT_FOLDER = "gan_generated_trees"
OUTPUT_FOLDER = "meshes"
THRESHOLD = 0.5

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# -----------------------------
# Pick a voxel file
# -----------------------------
files = [f for f in os.listdir(INPUT_FOLDER) if f.endswith(".npy")]

if len(files) == 0:
    raise FileNotFoundError(f"No .npy files found in {INPUT_FOLDER}")

file_name = files[0]
voxel = np.load(os.path.join(INPUT_FOLDER, file_name))

print("Loaded:", file_name)
print("Voxel shape:", voxel.shape)

# Convert to binary
voxel = voxel > THRESHOLD

# -----------------------------
# Marching Cubes
# -----------------------------
verts, faces, normals, values = measure.marching_cubes(voxel, level=0.5)

# Create mesh
mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)

# -----------------------------
# Save mesh
# -----------------------------
output_name = file_name.replace(".npy", ".obj")
output_path = os.path.join(OUTPUT_FOLDER, output_name)

mesh.export(output_path)

print("Mesh saved to:", output_path)
print("Vertices:", len(verts))
print("Faces:", len(faces))
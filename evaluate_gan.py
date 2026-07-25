import os
import numpy as np
from scipy.ndimage import label

FOLDER = "gan_generated_trees"

files = [f for f in os.listdir(FOLDER) if f.endswith(".npy")]

occupancies = []
components = []
valid_trees = 0

for file in files:

    tree = np.load(os.path.join(FOLDER, file))

    tree = tree > 0.5

    # Occupancy
    occupancy = np.sum(tree) / tree.size
    occupancies.append(occupancy)

    # Connected Components
    labeled, num_components = label(tree)
    components.append(num_components)

    # Simple validity check
    voxel_count = np.sum(tree)

    if voxel_count > 50:
        valid_trees += 1

validity = (valid_trees / len(files)) * 100

print("\n===== GAN Evaluation =====")
print(f"Trees Evaluated           : {len(files)}")
print(f"Average Occupancy         : {np.mean(occupancies):.6f}")
print(f"Average Components        : {np.mean(components):.2f}")
print(f"Tree Validity Percentage  : {validity:.2f}%")
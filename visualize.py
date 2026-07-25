import os
import random
import numpy as np
import matplotlib.pyplot as plt

folder = "dataset"
files = [f for f in os.listdir(folder) if f.endswith(".npy")]

for i in range(5):
    file_name = random.choice(files)
    tree = np.load(os.path.join(folder, file_name))

    print("Showing:", file_name)
    print("Shape:", tree.shape)
    print("Non-zero voxels:", np.sum(tree))

    voxels = tree > 0.5

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')

    ax.voxels(
        voxels,
        facecolors='#228B22',
        edgecolor='black'
    )

    ax.set_xlabel("X Axis")
    ax.set_ylabel("Y Axis")
    ax.set_zlabel("Z Axis")

    ax.set_xlim(0, 32)
    ax.set_ylim(0, 32)
    ax.set_zlim(0, 32)

    ax.view_init(elev=25, azim=45)

    ax.set_title(file_name)
    plt.tight_layout()
    plt.show()
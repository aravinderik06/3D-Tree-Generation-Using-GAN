import numpy as np
import random
import os

GRID_SIZE = 32
NUM_SAMPLES = 1000

def create_empty_grid():
    return np.zeros((GRID_SIZE, GRID_SIZE, GRID_SIZE), dtype=np.uint8)

def add_voxel_block(grid, x, y, z, radius=1):
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            for dz in range(-radius, radius + 1):
                xx = x + dx
                yy = y + dy
                zz = z + dz
                if 0 <= xx < GRID_SIZE and 0 <= yy < GRID_SIZE and 0 <= zz < GRID_SIZE:
                    grid[xx, yy, zz] = 1

def add_trunk(grid):
    center = GRID_SIZE // 2
    height = random.randint(15, 22)

    for z in range(height):
        add_voxel_block(grid, center, center, z, radius=1)

    return height

def add_branch(grid, start_x, start_y, start_z):
    length = random.randint(4, 8)

    dx = random.choice([-1, 1])
    dy = random.choice([-1, 1])

    x, y, z = start_x, start_y, start_z

    for _ in range(length):
        x += dx
        y += dy
        z += random.choice([0, 1])

        if 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE and 0 <= z < GRID_SIZE:
            add_voxel_block(grid, x, y, z, radius=1)

def generate_tree():
    grid = create_empty_grid()

    trunk_height = add_trunk(grid)
    center = GRID_SIZE // 2

    for _ in range(random.randint(3, 6)):
        branch_height = random.randint(trunk_height // 2, trunk_height - 1)
        add_branch(grid, center, center, branch_height)

    return grid

def save_dataset():
    os.makedirs("dataset", exist_ok=True)

    for i in range(NUM_SAMPLES):
        tree = generate_tree()
        np.save(f"dataset/tree_{i}.npy", tree)

        if i % 100 == 0:
            print(f"Generated {i} trees")

    print("Dataset generation complete.")

if __name__ == "__main__":
    save_dataset()
# config.py

import torch

PROJECT_NAME = "3D_TREE_GAN"

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Reproducibility
SEED = 42

# Voxel settings
VOXEL_SIZE = 32

# GAN settings
LATENT_DIM = 128
BATCH_SIZE = 16
LEARNING_RATE = 0.0002
EPOCHS = 100

# Paths
DATA_DIR = "data"
MODELS_DIR = "models"
OUTPUTS_DIR = "outputs"
CHECKPOINTS_DIR = "checkpoints"
import torch
import torch.nn as nn


class VoxelAutoencoder(nn.Module):

    def __init__(self):
        super(VoxelAutoencoder, self).__init__()

        # -----------------------------
        # Encoder
        # Input: 1 x 32 x 32 x 32
        # -----------------------------
        self.encoder = nn.Sequential(

            nn.Conv3d(
                in_channels=1,
                out_channels=8,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.ReLU(),

            nn.Conv3d(
                in_channels=8,
                out_channels=16,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.ReLU(),

            nn.Conv3d(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.ReLU()
        )

        # -----------------------------
        # Decoder
        # -----------------------------
        self.decoder = nn.Sequential(

            nn.ConvTranspose3d(
                in_channels=32,
                out_channels=16,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1
            ),
            nn.ReLU(),

            nn.ConvTranspose3d(
                in_channels=16,
                out_channels=8,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1
            ),
            nn.ReLU(),

            nn.ConvTranspose3d(
                in_channels=8,
                out_channels=1,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1
            ),
            nn.Sigmoid()
        )

    def forward(self, x):

        x = self.encoder(x)

        x = self.decoder(x)

        return x
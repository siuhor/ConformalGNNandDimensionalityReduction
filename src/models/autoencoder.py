import torch
from torch import nn


class FeatureAutoencoder(nn.Module):
    """Feature autoencoder architecture.
    
    Architecture and training hyperparameters follow Morehead et al. (2023),
    "Semi-Supervised Graph Learning Meets Dimensionality Reduction", ICMLA 2023.
    Reference implementation (MIT License, (c) 2021 Alex Morehead):
    https://github.com/amorehead/SSL-With-DR-And-GNNs/blob/main/autoencoder.py
    """

    def __init__(self, input_dim, latent_dim=100, hidden_dim=1024):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        return self.decode(self.encode(x))

import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, in_dim, hidden, latent):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, latent), nn.ReLU())

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, latent, hidden, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim), nn.Sigmoid())  # inputs are Min-Max scaled

    def forward(self, z):
        return self.net(z)


class DualDecoderAE(nn.Module):
    """Shared encoder E and two decoders: AE1 = D1(E(.)), AE2 = D2(E(.))."""

    def __init__(self, in_dim, hidden, latent):
        super().__init__()
        self.E = Encoder(in_dim, hidden, latent)
        self.D1 = Decoder(latent, hidden, in_dim)
        self.D2 = Decoder(latent, hidden, in_dim)


class SingleAE(nn.Module):
    """Baseline: same E and D as the dual model, a single decoder, MSE loss."""

    def __init__(self, in_dim, hidden, latent):
        super().__init__()
        self.E = Encoder(in_dim, hidden, latent)
        self.D = Decoder(latent, hidden, in_dim)

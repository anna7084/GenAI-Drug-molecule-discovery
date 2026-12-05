# models/vae_model.py
import torch
import torch.nn as nn

class VAE(nn.Module):
    def __init__(self, vocab_size, latent_dim=128, max_len=100):
        super(VAE, self).__init__()
        self.latent_dim = latent_dim
        self.vocab_size = vocab_size
        self.max_len = max_len

        # Encoder network
        self.encoder = nn.Sequential(
            nn.Linear(vocab_size * max_len, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU()
        )
        self.mu = nn.Linear(256, latent_dim)
        self.logvar = nn.Linear(256, latent_dim)

        # Decoder network
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, vocab_size * max_len)
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        # Flatten input and encode
        x = x.view(x.size(0), -1)
        encoded = self.encoder(x)
        mu = self.mu(encoded)
        logvar = self.logvar(encoded)
        
        # Sample from latent space
        z = self.reparameterize(mu, logvar)
        
        # Decode
        decoded = self.decoder(z)
        decoded = decoded.view(-1, self.max_len, self.vocab_size)
        return decoded, mu, logvar

    def encode(self, x):
        x = x.view(x.size(0), -1)
        encoded = self.encoder(x)
        mu = self.mu(encoded)
        logvar = self.logvar(encoded)
        return mu, logvar

    def decode(self, z):
        decoded = self.decoder(z)
        decoded = decoded.view(-1, self.max_len, self.vocab_size)
        return decoded
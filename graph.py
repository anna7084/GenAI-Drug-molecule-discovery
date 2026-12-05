import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from models.vae_model import VAE
from utils.preprocess import load_smiles, prepare_dataset
import pandas as pd
import os
from datetime import datetime

# Create directory for saving plots
os.makedirs('plots', exist_ok=True)

# Parameters
batch_size = 64
epochs = 50
learning_rate = 0.001
beta = 0.5  # KL weight for beta-VAE

# Load and prepare data
print("Loading data...")
smiles_list = load_smiles("D:/MEDICINE/data/zinc_smiles.csv")
print(f"Loaded {len(smiles_list)} SMILES strings")

# Prepare fingerprints dataset
print("Preparing dataset...")
fingerprints = prepare_dataset(smiles_list)
print(f"Dataset shape: {fingerprints.shape}")

# Convert to PyTorch tensors and normalize to 0-1 if needed
data = torch.FloatTensor(fingerprints)
# Ensure data is in range [0,1]
if data.max() > 1 or data.min() < 0:
    print("Normalizing data to range [0,1]")
    data = data.float() / data.max()

dataset = TensorDataset(data, data)  # For autoencoders, input = target
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Initialize model
vocab_size = data.shape[1]  # Vocabulary size from fingerprint dimension
print(f"Setting vocab_size to {vocab_size}")
max_len = 1  # For fingerprints, max_len=1 since we're not using sequence data
vae = VAE(vocab_size=vocab_size, latent_dim=128, max_len=max_len)

# Modified loss function
def loss_function(recon_x, x, mu, logvar, beta=beta):
    # First, ensure recon_x values are between 0 and 1 (apply sigmoid if needed)
    recon_x_safe = torch.sigmoid(recon_x) if recon_x.min() < 0 or recon_x.max() > 1 else recon_x
    
    # Reshape tensors properly
    recon_flat = recon_x_safe.view(-1, vocab_size)
    x_flat = x.view(-1, vocab_size)
    
    # Check tensor shapes before BCE
    print(f"recon_flat shape: {recon_flat.shape}, x_flat shape: {x_flat.shape}")
    print(f"recon range: [{recon_flat.min().item():.4f}, {recon_flat.max().item():.4f}]")
    print(f"input range: [{x_flat.min().item():.4f}, {x_flat.max().item():.4f}]")
    
    # Reconstruction loss (binary cross entropy for fingerprints)
    BCE = nn.BCELoss(reduction='sum')(recon_flat, x_flat)
    
    # KL divergence
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    return BCE + beta * KLD, BCE, KLD

# Alternative model definition with explicit sigmoid
class FixedVAE(VAE):
    def __init__(self, vocab_size, latent_dim=128, max_len=1):
        super().__init__(vocab_size, latent_dim, max_len)
        
        # Redefine decoder with explicit sigmoid at the end
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, vocab_size * max_len),
            nn.Sigmoid()  # Ensure output is between 0 and 1
        )

# Use fixed model
vae = FixedVAE(vocab_size=vocab_size, latent_dim=128, max_len=max_len)

# Optimizer
optimizer = optim.Adam(vae.parameters(), lr=learning_rate)

# Lists to store metrics
total_losses = []
bce_losses = []
kld_losses = []

# Training loop
print("Starting training...")
for epoch in range(epochs):
    epoch_loss = 0
    epoch_bce = 0
    epoch_kld = 0
    
    for batch_idx, (data, _) in enumerate(dataloader):
        optimizer.zero_grad()
        
        # Debug prints for first batch of first epoch
        if epoch == 0 and batch_idx == 0:
            print(f"Input shape: {data.shape}")
            print(f"Input range: [{data.min().item():.4f}, {data.max().item():.4f}]")
        
        recon_batch, mu, logvar = vae(data)
        
        # Debug prints for first batch of first epoch
        if epoch == 0 and batch_idx == 0:
            print(f"Output shape: {recon_batch.shape}")
            print(f"Output range: [{recon_batch.min().item():.4f}, {recon_batch.max().item():.4f}]")
        
        try:
            loss, bce, kld = loss_function(recon_batch, data, mu, logvar)
            loss.backward()
            epoch_loss += loss.item()
            epoch_bce += bce.item()
            epoch_kld += kld.item()
            optimizer.step()
            
            if batch_idx % 10 == 0:  # Increase frequency of reporting for debugging
                print(f'Epoch: {epoch+1}/{epochs}, Batch: {batch_idx}/{len(dataloader)}, '
                      f'Loss: {loss.item()/len(data):.4f}')
        except RuntimeError as e:
            print(f"Error in batch {batch_idx}: {e}")
            print(f"recon_batch range: [{recon_batch.min().item():.4f}, {recon_batch.max().item():.4f}]")
            print(f"data range: [{data.min().item():.4f}, {data.max().item():.4f}]")
            continue
    
    # Average loss for the epoch
    avg_loss = epoch_loss / len(dataloader.dataset)
    avg_bce = epoch_bce / len(dataloader.dataset)
    avg_kld = epoch_kld / len(dataloader.dataset)
    
    # Append to metrics lists
    total_losses.append(avg_loss)
    bce_losses.append(avg_bce)
    kld_losses.append(avg_kld)
    
    print(f'Epoch: {epoch+1}/{epochs}, Avg Loss: {avg_loss:.4f}, '
          f'BCE: {avg_bce:.4f}, KLD: {avg_kld:.4f}')

# Create timestamp for file naming
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# Save model
model_dir = 'models'
os.makedirs(model_dir, exist_ok=True)
torch.save(vae.state_dict(), f"{model_dir}/vae_model_{timestamp}.pth")
torch.save(vae.state_dict(), f"{model_dir}/vae_model.pth")  # Overwrite default model

# Plot training metrics
plt.figure(figsize=(12, 8))

# Plot total loss
plt.subplot(2, 1, 1)
plt.plot(range(1, epochs+1), total_losses, label='Total Loss', color='blue')
plt.title('VAE Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

# Plot BCE and KLD components
plt.subplot(2, 1, 2)
plt.plot(range(1, epochs+1), bce_losses, label='Reconstruction Loss (BCE)', color='green')
plt.plot(range(1, epochs+1), kld_losses, label='KL Divergence', color='red')
plt.title('Loss Components')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()

# Save plot
plt.savefig(f'plots/vae_training_{timestamp}.png')
plt.savefig('plots/vae_training_latest.png')  # Overwrite with latest plot
plt.show()

# Save metrics to CSV for further analysis
metrics_df = pd.DataFrame({
    'epoch': range(1, epochs+1),
    'total_loss': total_losses,
    'reconstruction_loss': bce_losses,
    'kl_divergence': kld_losses
})
metrics_df.to_csv(f'plots/vae_metrics_{timestamp}.csv', index=False)
metrics_df.to_csv('plots/vae_metrics_latest.csv', index=False)

print(f"Training complete! Model and plots saved.")

# Additional visualization: plot latent space (2D PCA projection of random samples)
try:
    from sklearn.decomposition import PCA

    def visualize_latent_space():
        # Generate latent vectors for a subset of data
        vae.eval()
        with torch.no_grad():
            subset = torch.FloatTensor(fingerprints[:min(1000, len(fingerprints))])
            # Normalize if needed
            if subset.max() > 1 or subset.min() < 0:
                subset = subset.float() / subset.max()
                
            encoded = vae.encoder(subset.view(subset.size(0), -1))
            mu = vae.mu(encoded)
            
        # Apply PCA to reduce to 2D
        pca = PCA(n_components=2)
        z_pca = pca.fit_transform(mu.numpy())
        
        # Plot
        plt.figure(figsize=(10, 8))
        plt.scatter(z_pca[:, 0], z_pca[:, 1], alpha=0.6, s=10)
        plt.title('2D PCA of VAE Latent Space')
        plt.xlabel('Principal Component 1')
        plt.ylabel('Principal Component 2')
        plt.grid(True)
        
        # Save plot
        plt.savefig(f'plots/latent_space_{timestamp}.png')
        plt.savefig('plots/latent_space_latest.png')
        plt.show()

    visualize_latent_space()
except Exception as e:
    print(f"Could not visualize latent space: {e}")
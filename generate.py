# generate.py
import torch
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw
from models.vae_model import VAE
from utils.vocab import get_vocab_size, tokens_to_smiles

def load_model():
    """Load the trained VAE model."""
    # Initialize model with the correct vocabulary size
    vocab_size = get_vocab_size()
    vae = VAE(vocab_size=vocab_size, max_len=100)
    
    try:
        vae.load_state_dict(torch.load("models/vae_model.pth", map_location='cpu'))
        vae.eval()
        return vae
    except FileNotFoundError:
        raise FileNotFoundError("Model not found at 'models/vae_model.pth'. Please train the model first.")

def sanitize_smiles(smiles):
    """Try to fix and validate a SMILES string."""
    # Remove any invalid characters
    clean_smiles = ''.join(c for c in smiles if c in "CNOPSFIBrClcnops#()[]=+-@.")
    
    # Try to parse with RDKit
    mol = Chem.MolFromSmiles(clean_smiles)
    if mol:
        return Chem.MolToSmiles(mol), mol  # Return canonicalized SMILES
    return None, None

def generate_smiles(num_molecules, temperature=1.0):
    """
    Generate new SMILES strings using the VAE model with improved sampling.
    
    Args:
        num_molecules: Number of molecules to generate
        temperature: Controls randomness (higher = more diverse)
    
    Returns:
        A list of generated SMILES strings
    """
    # Load the model
    vae = load_model()
    
    valid_smiles = []
    total_attempts = 0
    max_attempts = num_molecules * 10  # Try harder to get enough molecules
    
    while len(valid_smiles) < num_molecules and total_attempts < max_attempts:
        # Generate more at once to improve efficiency
        batch_size = min(64, num_molecules * 2)
        total_attempts += batch_size
        
        with torch.no_grad():
            # Generate samples from latent space
            z = torch.randn(batch_size, vae.latent_dim) * temperature
            
            # Decode latent vectors
            decoded = vae.decode(z)  # Shape: [batch, max_len, vocab_size]
            
            # Apply softmax to get probabilities
            probs = torch.softmax(decoded, dim=-1)
            
            # Sample tokens based on temperature
            if temperature > 0.5:
                # Sample from distribution for higher diversity
                indices = torch.multinomial(probs.reshape(-1, probs.size(-1)), 1).reshape(batch_size, -1)
            else:
                # Use argmax for more conservative sampling
                indices = torch.argmax(probs, dim=-1)
            
            # Convert to SMILES strings
            for idx_seq in indices:
                smiles = tokens_to_smiles(idx_seq.tolist())
                # Try to sanitize the SMILES
                sanitized, _ = sanitize_smiles(smiles)
                if sanitized and len(sanitized) >= 5:  # Ensure non-empty and reasonably sized
                    valid_smiles.append(sanitized)
                    if len(valid_smiles) >= num_molecules:
                        break
    
    # Deduplicate
    valid_smiles = list(set(valid_smiles))
    return valid_smiles

def generate_molecules(num_molecules, mw_range=(0, 1000), logp_range=(-5, 10), 
                       temperature=1.0, max_attempts=100):
    """
    Generate molecules with desired properties.
    Use much wider default ranges to ensure we get some valid molecules.
    """
    result = []
    attempts = 0
    
    # Generate a much larger initial batch to filter from
    initial_batch_size = num_molecules * 5
    
    while len(result) < num_molecules and attempts < max_attempts:
        # Generate a batch of molecules
        smiles_list = generate_smiles(initial_batch_size, temperature=temperature)
        
        # Filter by properties
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol:
                # Calculate properties
                mw = Descriptors.MolWt(mol)
                logp = Descriptors.MolLogP(mol)
                
                # Check against ranges
                if mw_range[0] <= mw <= mw_range[1] and logp_range[0] <= logp <= logp_range[1]:
                    # Add to results with properties
                    props = {
                        'mw': mw,
                        'logp': logp,
                        'h_donors': Descriptors.NumHDonors(mol),
                        'h_acceptors': Descriptors.NumHAcceptors(mol),
                        'rotatable_bonds': Descriptors.NumRotatableBonds(mol),
                        'tpsa': Descriptors.TPSA(mol)
                    }
                    result.append((smi, mol, props))
                    if len(result) >= num_molecules:
                        break
        
        attempts += 1
        # Adjust temperature if we're struggling to find molecules
        if attempts > max_attempts / 2 and len(result) < num_molecules / 2:
            temperature = min(2.0, temperature * 1.2)  # Increase diversity
            
    return result[:num_molecules]  # Ensure we don't return too many
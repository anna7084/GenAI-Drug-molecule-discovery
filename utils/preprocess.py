# utils/preprocess.py
import torch
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from utils.vocab import tokenize_smiles, get_vocab_size

def load_smiles(file_path="data/zinc_smiles.csv"):
    """Load SMILES strings from a CSV file."""
    try:
        df = pd.read_csv(file_path)
        smiles_list = df['smiles'].dropna().tolist()
        return smiles_list
    except Exception as e:
        print(f"Error loading SMILES data: {e}")
        return []

def prepare_dataset(smiles_list, max_len=100):
    """
    Convert SMILES strings to one-hot encoded tensors.
    """
    vocab_size = get_vocab_size()
    X = []
    
    for smi in smiles_list:
        if not smi or len(smi) > 150:  # Skip empty or too long SMILES
            continue
            
        try:
            # Tokenize SMILES string
            tokens = tokenize_smiles(smi, max_len)
            
            # Convert to one-hot encoding
            one_hot = np.zeros((max_len, vocab_size))
            for i, token in enumerate(tokens):
                if i < max_len:
                    one_hot[i, token] = 1
                    
            X.append(one_hot.flatten())
        except:
            continue
            
    return np.array(X, dtype=np.float32)

def smiles_to_mol(smiles):
    """Convert a SMILES string to an RDKit molecule object."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return mol

def calculate_properties(mol):
    """Calculate basic molecular properties."""
    if mol is None:
        return None
        
    props = {
        'mw': Descriptors.MolWt(mol),
        'logp': Descriptors.MolLogP(mol),
        'h_donors': Descriptors.NumHDonors(mol),
        'h_acceptors': Descriptors.NumHAcceptors(mol),
        'rotatable_bonds': Descriptors.NumRotatableBonds(mol),
        'tpsa': Descriptors.TPSA(mol)
    }
    return props

def filter_molecules(smiles_list, mw_range=(0, 500), logp_range=(-2, 5)):
    """Filter molecules by property ranges."""
    filtered = []
    
    for smi in smiles_list:
        mol = smiles_to_mol(smi)
        if mol:
            mw = Descriptors.MolWt(mol)
            logp = Descriptors.MolLogP(mol)
            
            if mw_range[0] <= mw <= mw_range[1] and logp_range[0] <= logp <= logp_range[1]:
                props = calculate_properties(mol)
                filtered.append((smi, mol, props))
                
    return filtered
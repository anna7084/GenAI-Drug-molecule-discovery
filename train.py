import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from models.transformer_model import SmilesTransformer
from utils.preprocess import load_smiles
from utils.vocab import (
    PAD_IDX,
    encode_smiles,
    get_vocab_size,
)


MAX_LEN = 160


def prepare_sequences(smiles_list, max_len=MAX_LEN):
    """Encode valid SMILES as padded token sequences for language-model training."""
    sequences = []
    skipped = 0
    for smiles in smiles_list:
        try:
            sequences.append(encode_smiles(smiles, max_len=max_len))
        except ValueError:
            skipped += 1
    return sequences, skipped


def train_transformer(
    batch_size=32,
    epochs=50,
    learning_rate=0.0003,
    save_path="models/transformer_model.pth",
    data_path="data/zinc_smiles.csv",
):
    """Train a causal Transformer language model on the SMILES CSV."""
    smiles = load_smiles(data_path)
    if not smiles:
        raise ValueError(f"No SMILES were loaded from {data_path}")

    sequences, skipped = prepare_sequences(smiles)
    if not sequences:
        raise ValueError("No SMILES fit the Transformer vocabulary and sequence length")
    if skipped:
        print(f"Skipped {skipped} unsupported or overlength SMILES strings.")

    inputs = torch.tensor(sequences, dtype=torch.long)
    dataset = TensorDataset(inputs[:, :-1], inputs[:, 1:])
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = SmilesTransformer(
        vocab_size=get_vocab_size(), max_len=MAX_LEN, padding_idx=PAD_IDX
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    model.train()

    print(f"Training Transformer on {len(sequences)} SMILES strings.")
    for epoch in range(epochs):
        total_loss = 0.0
        for input_ids, targets in tqdm(
            dataloader, desc=f"Epoch {epoch + 1}/{epochs}"
        ):
            optimizer.zero_grad()
            logits = model(input_ids)
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        average_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch + 1}/{epochs} - Average loss: {average_loss:.4f}")

    model_dir = os.path.dirname(save_path)
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"Saved Transformer model to {save_path}")
    return True


if __name__ == "__main__":
    train_transformer()

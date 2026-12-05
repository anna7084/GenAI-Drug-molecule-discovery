import math

import torch
import torch.nn as nn


class SmilesTransformer(nn.Module):
    """A decoder-only Transformer language model for character-level SMILES."""

    def __init__(
        self,
        vocab_size,
        max_len=160,
        d_model=128,
        nhead=4,
        num_layers=4,
        dim_feedforward=512,
        dropout=0.1,
        padding_idx=0,
    ):
        super().__init__()
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead")

        self.max_len = max_len
        self.token_embedding = nn.Embedding(
            vocab_size, d_model, padding_idx=padding_idx
        )
        self.position_embedding = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.output = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids):
        batch_size, sequence_length = input_ids.shape
        if sequence_length > self.max_len:
            raise ValueError(
                f"Input sequence exceeds the model limit of {self.max_len} tokens"
            )

        positions = torch.arange(sequence_length, device=input_ids.device)
        hidden = self.token_embedding(input_ids) * math.sqrt(
            self.token_embedding.embedding_dim
        )
        hidden = hidden + self.position_embedding(positions).unsqueeze(0)

        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                device=input_ids.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        )
        padding_mask = input_ids.eq(0)
        hidden = self.transformer(
            hidden, mask=causal_mask, src_key_padding_mask=padding_mask
        )
        return self.output(hidden)

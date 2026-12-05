import string

import numpy as np
import torch

PAD_TOKEN = "<PAD>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"

SMILES_CHARS = sorted(set(string.ascii_letters + string.digits + "#%()-+./:=@[]\\_*"))
SMILES_VOCAB = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN] + SMILES_CHARS
char_to_idx = {char: idx for idx, char in enumerate(SMILES_VOCAB)}
idx_to_char = {idx: char for idx, char in enumerate(SMILES_VOCAB)}
PAD_IDX = char_to_idx[PAD_TOKEN]
BOS_IDX = char_to_idx[BOS_TOKEN]
EOS_IDX = char_to_idx[EOS_TOKEN]
UNK_IDX = char_to_idx[UNK_TOKEN]


def get_vocab_size():
    """Return the size of the SMILES character vocabulary."""
    return len(SMILES_VOCAB)


def encode_smiles(smiles, max_len=160):
    """Encode a SMILES string with beginning/end markers and padding."""
    if len(smiles) + 2 > max_len:
        raise ValueError(f"SMILES exceeds the maximum sequence length of {max_len - 2}")
    unknown = [char for char in smiles if char not in char_to_idx]
    if unknown:
        raise ValueError(f"Unsupported SMILES characters: {''.join(sorted(set(unknown)))}")

    tokens = [BOS_IDX]
    tokens.extend(char_to_idx[char] for char in smiles)
    tokens.append(EOS_IDX)
    return tokens + [PAD_IDX] * (max_len - len(tokens))


def tokenize_smiles(smiles, max_len=160):
    """Compatibility alias for encoding a SMILES string as token IDs."""
    return encode_smiles(smiles, max_len)


def tokens_to_smiles(tokens):
    """Decode token IDs into a SMILES string, omitting special tokens."""
    chars = []
    for token in tokens:
        index = int(token)
        if index == EOS_IDX:
            break
        if index in (PAD_IDX, BOS_IDX):
            continue
        if index != UNK_IDX:
            chars.append(idx_to_char.get(index, ""))
    return "".join(chars)


def smiles_to_one_hot(smiles, max_len=160):
    """Convert encoded SMILES tokens into a one-hot tensor."""
    tokens = encode_smiles(smiles, max_len)
    one_hot = torch.zeros(max_len, get_vocab_size())
    for position, token in enumerate(tokens):
        one_hot[position, token] = 1.0
    return one_hot


def one_hot_to_smiles(one_hot):
    """Decode a one-hot or logits tensor to a SMILES string."""
    if isinstance(one_hot, torch.Tensor):
        tokens = one_hot.argmax(dim=-1).tolist()
    else:
        tokens = np.argmax(one_hot, axis=-1).tolist()
    return tokens_to_smiles(tokens)

from pathlib import Path

import torch

from .tokenizer import ByteTokenizer


def load_tokens(path: str | Path, tokenizer: ByteTokenizer) -> torch.Tensor:
    text = Path(path).read_text(encoding="utf-8")
    tokens = tokenizer.encode(text)
    if len(tokens) < 2:
        raise ValueError("training data must contain at least two tokens")
    return torch.tensor(tokens, dtype=torch.long)


def get_batch(
    tokens: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(tokens) <= block_size:
        raise ValueError("training data must be longer than block_size")
    starts = torch.randint(0, len(tokens) - block_size - 1, (batch_size,))
    x = torch.stack([tokens[i : i + block_size] for i in starts])
    y = torch.stack([tokens[i + 1 : i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


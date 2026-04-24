"""Hyperparameters. Tweak here, not in train.py."""
from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 256       # byte-level: every UTF-8 byte is a token
    block_size: int = 256       # context window (tokens the model sees at once)
    n_layer: int = 8            # transformer blocks
    n_head: int = 6             # attention heads per block
    n_embd: int = 192           # embedding / hidden dim (must be divisible by n_head)
    dropout: float = 0.1


@dataclass
class TrainConfig:
    # data
    data_dir: str = "data"
    checkpoint_dir: str = "checkpoints"

    # optimization
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup_steps: int = 150
    max_steps: int = 5000
    lr_decay: bool = True       # cosine decay to min_lr over max_steps
    min_lr: float = 3e-5

    # eval / logging
    eval_interval: int = 250
    eval_iters: int = 50
    log_interval: int = 25
    topk_acc: int = 5            # report top-k accuracy alongside loss

    # qualitative snapshot printed every eval so you can watch learning happen
    snapshot_prompt: str = "ROMEO:\n"
    snapshot_tokens: int = 120
    snapshot_seed: int = 42

    # device
    device: str = "mps"         # "mps" on Apple Silicon, "cuda" on nvidia, "cpu" fallback
    compile: bool = False       # torch.compile — off by default on MPS
    seed: int = 1337

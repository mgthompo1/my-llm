"""Sample text from a trained checkpoint.

Usage:
    python generate.py
    python generate.py --prompt "ROMEO:" --max_new_tokens 500
    python generate.py --ckpt checkpoints/best.pt --temperature 0.8 --top_k 40
"""
import argparse
from pathlib import Path

import torch

from config import ModelConfig
from model import GPT

ROOT = Path(__file__).parent


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="checkpoints/latest.pt")
    parser.add_argument("--prompt", type=str, default="\n")
    parser.add_argument("--max_new_tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    device = pick_device()
    ckpt_path = ROOT / args.ckpt
    if not ckpt_path.exists():
        raise FileNotFoundError(f"{ckpt_path} not found — train first: python train.py")
    ck = torch.load(ckpt_path, map_location=device)

    mcfg = ModelConfig(**ck["model_config"])
    model = GPT(mcfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    # encode prompt as UTF-8 bytes
    prompt_bytes = args.prompt.encode("utf-8")
    idx = torch.tensor([list(prompt_bytes)], dtype=torch.long, device=device)
    if idx.size(1) == 0:
        idx = torch.tensor([[ord("\n")]], dtype=torch.long, device=device)

    out = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    out_bytes = bytes(out[0].tolist())
    # errors='replace' because a partial UTF-8 sequence at the tail is possible
    print(out_bytes.decode("utf-8", errors="replace"))


if __name__ == "__main__":
    main()

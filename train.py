"""Training loop. Supports resuming from checkpoint so you can train more
later on the same or new data.

Usage:
    python train.py                    # fresh training
    python train.py --resume           # continue from checkpoints/latest.pt
    python train.py --resume --max_steps 6000   # train 3000 more steps on top
"""
import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from config import ModelConfig, TrainConfig
from model import GPT

ROOT = Path(__file__).parent


def pick_device(requested: str) -> str:
    if requested == "mps" and torch.backends.mps.is_available():
        return "mps"
    if requested == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_split(data_dir: Path, split: str) -> np.ndarray:
    path = data_dir / f"{split}.bin"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing — run `python prepare_data.py` first")
    # uint8 because we're byte-level (vocab 0-255)
    return np.fromfile(path, dtype=np.uint8)


def get_batch(data: np.ndarray, block_size: int, batch_size: int, device: str):
    ix = np.random.randint(0, len(data) - block_size - 1, size=(batch_size,))
    x = np.stack([data[i : i + block_size] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1 : i + 1 + block_size] for i in ix]).astype(np.int64)
    x = torch.from_numpy(x).to(device, non_blocking=True)
    y = torch.from_numpy(y).to(device, non_blocking=True)
    return x, y


@torch.no_grad()
def estimate_loss(model, train_data, val_data, tcfg: TrainConfig, mcfg: ModelConfig):
    """Return mean loss and top-k accuracy on each split."""
    out = {}
    model.eval()
    k_acc = max(1, tcfg.topk_acc)
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(tcfg.eval_iters)
        correct = 0
        total = 0
        for i in range(tcfg.eval_iters):
            x, y = get_batch(data, mcfg.block_size, tcfg.batch_size, tcfg.device)
            logits, loss = model(x, y)
            losses[i] = loss.item()
            # top-k: is the target in the k most-likely predictions at each position?
            topk = logits.topk(k_acc, dim=-1).indices            # (B, T, k)
            hits = (topk == y.unsqueeze(-1)).any(dim=-1)         # (B, T)
            correct += hits.sum().item()
            total += hits.numel()
        out[split] = {
            "loss": losses.mean().item(),
            f"top{k_acc}": correct / max(1, total),
        }
    model.train()
    return out


@torch.no_grad()
def qualitative_snapshot(model, tcfg: TrainConfig, mcfg: ModelConfig) -> str:
    """Generate a short fixed-seed sample so you can eyeball learning progress."""
    model.eval()
    # save & restore RNG state so the training dataloader isn't perturbed
    rng_state = torch.random.get_rng_state()
    mps_rng_state = torch.mps.get_rng_state() if tcfg.device == "mps" else None
    torch.manual_seed(tcfg.snapshot_seed)

    prompt_bytes = tcfg.snapshot_prompt.encode("utf-8") or b"\n"
    idx = torch.tensor([list(prompt_bytes)], dtype=torch.long, device=tcfg.device)
    out = model.generate(idx, max_new_tokens=tcfg.snapshot_tokens, temperature=0.9, top_k=40)
    text = bytes(out[0].tolist()).decode("utf-8", errors="replace")

    torch.random.set_rng_state(rng_state)
    if mps_rng_state is not None:
        torch.mps.set_rng_state(mps_rng_state)
    model.train()
    return text


ARCH_KEYS = ("n_layer", "n_head", "n_embd", "vocab_size")


def _safe_load_resume(model, optimizer, ck: dict, mcfg: ModelConfig):
    """Resume a checkpoint, allowing block_size to grow. Reject arch changes."""
    saved = ck.get("model_config", {})
    current = mcfg.__dict__

    arch_diff = {k: (saved.get(k), current[k]) for k in ARCH_KEYS if saved.get(k) != current[k]}
    if arch_diff:
        lines = [f"  {k}: checkpoint={old} current={new}" for k, (old, new) in arch_diff.items()]
        raise RuntimeError(
            "cannot resume: architecture changed\n" + "\n".join(lines)
            + "\ntrain from scratch (remove --resume) or revert config.py"
        )

    old_bs = saved.get("block_size", current["block_size"])
    new_bs = current["block_size"]
    sd = ck["model"]

    if new_bs != old_bs:
        print(f"  block_size changed: {old_bs} -> {new_bs}")
        if new_bs > old_bs:
            # expand pos_emb: keep the first old_bs rows, leave the rest at random init
            old_pos = sd["pos_emb.weight"]
            new_pos = model.state_dict()["pos_emb.weight"].clone()
            new_pos[:old_bs] = old_pos
            sd["pos_emb.weight"] = new_pos
            print(f"  expanded pos_emb; positions {old_bs}..{new_bs-1} start fresh")
        else:
            sd["pos_emb.weight"] = sd["pos_emb.weight"][:new_bs]
            print(f"  truncated pos_emb to {new_bs} rows")
        # the buffered causal mask is re-registered at construction with the new size,
        # so drop the old one from the state dict to avoid shape mismatch
        sd.pop("blocks.0.attn.mask", None)
        for i in range(mcfg.n_layer):
            sd.pop(f"blocks.{i}.attn.mask", None)

    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        print(f"  warning: unexpected keys ignored: {unexpected}")
    if missing:
        # mask buffers are fine to be "missing" from the dict — they're re-registered
        real_missing = [k for k in missing if not k.endswith(".attn.mask")]
        if real_missing:
            print(f"  warning: missing keys reinitialized: {real_missing}")

    # optimizer state is tied to parameter tensors; if pos_emb was resized, its
    # Adam moments are stale. Cleanest: reset the optimizer's state for that param.
    if new_bs != old_bs:
        optimizer.state = {}
        print("  reset optimizer state (safe default after pos_emb resize)")
    else:
        optimizer.load_state_dict(ck["optimizer"])


def get_lr(step: int, tcfg: TrainConfig) -> float:
    if not tcfg.lr_decay:
        return tcfg.learning_rate
    if step < tcfg.warmup_steps:
        return tcfg.learning_rate * step / max(1, tcfg.warmup_steps)
    if step > tcfg.max_steps:
        return tcfg.min_lr
    # cosine decay from lr -> min_lr
    decay_ratio = (step - tcfg.warmup_steps) / max(1, tcfg.max_steps - tcfg.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return tcfg.min_lr + coeff * (tcfg.learning_rate - tcfg.min_lr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="resume from checkpoints/latest.pt")
    parser.add_argument("--max_steps", type=int, default=None, help="override TrainConfig.max_steps")
    parser.add_argument("--batch_size", type=int, default=None)
    args = parser.parse_args()

    mcfg = ModelConfig()
    tcfg = TrainConfig()
    if args.max_steps is not None:
        tcfg.max_steps = args.max_steps
    if args.batch_size is not None:
        tcfg.batch_size = args.batch_size

    tcfg.device = pick_device(tcfg.device)
    print(f"device: {tcfg.device}")

    torch.manual_seed(tcfg.seed)
    if tcfg.device == "cuda":
        torch.cuda.manual_seed(tcfg.seed)

    data_dir = ROOT / tcfg.data_dir
    ckpt_dir = ROOT / tcfg.checkpoint_dir
    ckpt_dir.mkdir(exist_ok=True)

    train_data = load_split(data_dir, "train")
    val_data = load_split(data_dir, "val")
    print(f"train bytes: {len(train_data):,}   val bytes: {len(val_data):,}")

    model = GPT(mcfg).to(tcfg.device)
    print(f"model params: {model.num_params():,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tcfg.learning_rate,
        weight_decay=tcfg.weight_decay,
        betas=(0.9, 0.95),
    )

    start_step = 0
    best_val = float("inf")
    ckpt_path = ckpt_dir / "latest.pt"
    if args.resume:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"{ckpt_path} not found — cannot resume")
        ck = torch.load(ckpt_path, map_location=tcfg.device)
        _safe_load_resume(model, optimizer, ck, mcfg)
        start_step = ck["step"]
        best_val = ck.get("best_val", float("inf"))
        print(f"resumed from step {start_step}  best_val={best_val:.4f}")

    model.train()
    t0 = time.time()
    for step in range(start_step, tcfg.max_steps + 1):
        lr = get_lr(step, tcfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        x, y = get_batch(train_data, mcfg.block_size, tcfg.batch_size, tcfg.device)
        _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        optimizer.step()

        if step % tcfg.log_interval == 0:
            elapsed = time.time() - t0
            print(f"step {step:5d}  loss {loss.item():.4f}  lr {lr:.2e}  elapsed {elapsed:.1f}s")

        if step > 0 and (step % tcfg.eval_interval == 0 or step == tcfg.max_steps):
            metrics = estimate_loss(model, train_data, val_data, tcfg, mcfg)
            k = tcfg.topk_acc
            print(
                f"  -> eval  "
                f"train loss {metrics['train']['loss']:.4f} top{k} {metrics['train'][f'top{k}']*100:.1f}%   "
                f"val loss {metrics['val']['loss']:.4f} top{k} {metrics['val'][f'top{k}']*100:.1f}%"
            )
            sample = qualitative_snapshot(model, tcfg, mcfg)
            # indent the sample so it's visually distinct from training logs
            indented = "\n".join("     " + line for line in sample.splitlines())
            print(f"  -> snapshot (seed={tcfg.snapshot_seed}):\n{indented}")
            is_best = metrics["val"]["loss"] < best_val
            if is_best:
                best_val = metrics["val"]["loss"]
            payload = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "best_val": best_val,
                "model_config": mcfg.__dict__,
            }
            torch.save(payload, ckpt_path)
            if is_best:
                torch.save(payload, ckpt_dir / "best.pt")
            print(f"  -> saved checkpoint (best={is_best})")

    print(f"done. best val loss: {best_val:.4f}")


if __name__ == "__main__":
    main()

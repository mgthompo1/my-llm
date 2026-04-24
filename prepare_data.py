"""Download a text corpus and dump it as uint8 bytes for training.

Byte-level tokenization: every UTF-8 byte is a token (0-255). Means we never
need a vocab file, and you can point this at ANY text later — Shakespeare,
your own writing, code, Givvv docs — without rebuilding the tokenizer.

Usage:
    python prepare_data.py                        # download tiny shakespeare
    python prepare_data.py --input my-notes.txt   # use your own text file
    python prepare_data.py --append extra.txt     # append to existing input.txt
"""
import argparse
import os
from pathlib import Path

import numpy as np
import requests

DATA_DIR = Path(__file__).parent / "data"
SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/"
    "tinyshakespeare/input.txt"
)


def download_shakespeare() -> str:
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / "input.txt"
    if not path.exists():
        print(f"downloading tiny shakespeare -> {path}")
        r = requests.get(SHAKESPEARE_URL, timeout=30)
        r.raise_for_status()
        path.write_text(r.text, encoding="utf-8")
    return path.read_text(encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default=None,
                        help="path to a text file; defaults to tiny shakespeare")
    parser.add_argument("--append", type=str, default=None,
                        help="append this text file to data/input.txt before prepping")
    parser.add_argument("--val_frac", type=float, default=0.1)
    args = parser.parse_args()

    DATA_DIR.mkdir(exist_ok=True)

    if args.append:
        with open(DATA_DIR / "input.txt", "a", encoding="utf-8") as f:
            f.write("\n\n")
            f.write(Path(args.append).read_text(encoding="utf-8"))
        print(f"appended {args.append} to data/input.txt")

    if args.input:
        text = Path(args.input).read_text(encoding="utf-8")
        (DATA_DIR / "input.txt").write_text(text, encoding="utf-8")
    else:
        text = download_shakespeare()

    data = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
    n_val = int(len(data) * args.val_frac)
    train = data[:-n_val]
    val = data[-n_val:]

    train.tofile(DATA_DIR / "train.bin")
    val.tofile(DATA_DIR / "val.bin")

    print(f"chars (bytes):  total={len(data):,}  train={len(train):,}  val={len(val):,}")
    print(f"unique bytes used: {len(set(data.tolist()))}  (vocab_size in config stays 256)")
    print(f"wrote {DATA_DIR / 'train.bin'} and {DATA_DIR / 'val.bin'}")


if __name__ == "__main__":
    main()

# my-llm

A tiny GPT you can train on your laptop. Byte-level tokenizer (no vocab files),
~2.7M parameters, trains on Apple Silicon MPS.

## First run

```bash
# one-time setup
source .venv/bin/activate
python prepare_data.py    # downloads tiny shakespeare into data/
python train.py           # trains ~3000 steps (~10-15 min on M1)
python generate.py        # samples text from the trained model
```

## Continuing training later

Everything is designed so you can keep training.

### More steps on the same data

```bash
python train.py --resume --max_steps 6000
```

### Adding new text to the corpus

```bash
# replace data entirely
python prepare_data.py --input path/to/your.txt
python train.py --resume    # keep model weights, train on the new text

# OR append to the existing corpus
python prepare_data.py --append path/to/extra.txt
python train.py --resume
```

Because tokens are raw UTF-8 bytes, you can throw *any* text at it — code,
notes, emails, JSON — without rebuilding a tokenizer.

## Reality check

This is a ~2.7M-parameter model. On tiny shakespeare it learns to produce
text that *looks like* Shakespeare — correct punctuation, recognizable names,
plausible rhythm, but the sentences are nonsense. That is the ceiling for a
model this size.

To make something actually useful for a domain, the realistic path is **not**
to keep scaling this up on a laptop — it's to LoRA-fine-tune an existing open
base model (e.g. Llama 3.2 1B, Qwen 2.5 1.5B) on domain data. That's a
different project; this one is about understanding the pieces.

## Project layout

```
my-llm/
  config.py            # model + training hyperparameters
  model.py             # GPT architecture (attention, MLP, block, GPT)
  prepare_data.py      # download / dump train.bin + val.bin
  train.py             # training loop with checkpoint resume
  generate.py          # sampling
  data/                # input.txt, train.bin, val.bin
  checkpoints/         # latest.pt, best.pt
```

## Knobs worth turning

In `config.py`:

- `block_size` (context window): bigger = more context but more memory. 128 is safe on 8GB.
- `n_layer`, `n_head`, `n_embd`: model size. Doubling `n_embd` ~4x's compute.
- `max_steps`: how long to train. Val loss usually still drops past 3000.
- `batch_size`: lower if you get MPS out-of-memory errors.

In `generate.py`:

- `--temperature` (0.5–1.2): lower = more deterministic, higher = more creative.
- `--top_k` (10–100): only sample from the top-k most likely tokens.

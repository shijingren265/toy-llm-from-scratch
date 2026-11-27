# Toy LLM from Scratch

A single Jupyter notebook that builds a **~13M-parameter decoder-only language model** in native PyTorch and trains it end-to-end:

**Pretrain → SFT → LoRA → DPO → GRPO → Chat**

No `transformers.Trainer`, no `peft`, no `trl` — every model class, training loop, and algorithm is written out in the notebook.

## Requirements

- Python 3.10+ (tested on 3.13)
- PyTorch 2.2+ on Apple Silicon (MPS) or NVIDIA CUDA; CPU works for `SMOKE` mode
- The packages in `requirements.txt`

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Open `toy_llm.ipynb` and select the **Python 3** kernel.

## Run

1. **Dry run (recommended first):** in the setup cell set `SMOKE = True`, then **Run All**.
   Uses a tiny synthetic corpus/model, writes to `out_smoke/`, `checkpoints_smoke/`, `data_smoke/`, and finishes in ~2 minutes.
2. **Real run:** set `SMOKE = False`, then **Run All**.

## Knobs (setup cell)

| Variable | Meaning |
|---|---|
| `SMOKE` | `True` = tiny synthetic end-to-end validation |
| `RUN_UPTO` | stop after stage N: 4 pretrain, 5 SFT, 6 LoRA, 7 DPO, 8 GRPO, 9 eval |
| `FORCE` | `True` = ignore cached artifacts/checkpoints and retrain |
| `USE_BF16` | `False` = fp32 fallback if MPS produces NaN |
| `SEED` | RNG seed |

Stages are **idempotent**: if an artifact exists it is loaded and the stage is skipped.

## Artifacts

| Stage | File |
|---|---|
| Tokenizer (BPE, vocab 8192) | `out/tokenizer.json` |
| Base model | `out/pretrain.pt` |
| Instruction-tuned | `out/full_sft.pt` |
| LoRA adapter / merged persona | `out/lora_identity.pt`, `out/lora_merged.pt` |
| Preference-optimized | `out/dpo.pt` |
| RL-tuned | `out/grpo.pt` |
| Resumable state | `checkpoints/*.pt` (every 200 steps) |
| Cached tokenized data | `data/*.pt` |

The final cell can also write `requirements-freeze.txt` (gitignored).

## Expected time

Measured on Apple Silicon (MPS, bf16), 1 epoch of pretraining:

| Stage | Data | Time |
|---|---|---|
| Pretrain | 100k TinyStories | ~10 min |
| SFT | 20k instruction pairs | ~2–5 min |
| LoRA | 64 persona examples | ~1–2 min |
| DPO | 5k preference pairs | ~2–5 min |
| GRPO | 100 prompts × 4 samples | ~2–5 min |

The full pipeline runs in roughly 15–20 minutes on an Apple M-series GPU. An RTX 3090 is roughly 4–6× faster for training. Timings vary with hardware; `SMOKE = True` validates the pipeline in ~2 minutes.

## Data

- Pretrain: `roneneldan/TinyStories` (`text` column)
- SFT / DPO / GRPO: `skeskinen/TinyStories-Instruct-hf` (parses `Summary:` / `Words:` / `Story:` blocks)

Datasets are streamed from the Hugging Face Hub and cached into `data/`. Set `HF_TOKEN` if you hit rate limits.

## What to expect

A 13M model trained on TinyStories is a **simple story generator / basic instruction follower**, not a general chatbot. That is the point: you see every training stage work end-to-end.

## Acknowledgements

This project is an independent, educational implementation inspired by
[MiniMind](https://github.com/jingyaogong/minimind) (Apache-2.0) by Jingyao Gong.
MiniMind demonstrates the same from-scratch pipeline (pretrain → SFT → LoRA → DPO → GRPO);
no MiniMind source code is vendored in this repository.

Datasets: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) and
[TinyStories-Instruct](https://huggingface.co/datasets/skeskinen/TinyStories-Instruct-hf).

## License

MIT — see [LICENSE](LICENSE). MiniMind is Apache-2.0 and is credited above; this project's code is original.

## Troubleshooting

See the **Troubleshooting** section at the bottom of the notebook (MPS NaN, OOM, slow downloads, retraining a single stage).

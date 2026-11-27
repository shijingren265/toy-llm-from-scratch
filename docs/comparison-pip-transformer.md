# Contrast: `toy-llm-from-scratch` vs `shijingren265/pip-transformer`

Date: 2026-11-26

Compared:
- **Yours**: `toy_llm.ipynb` — ~13M Llama-style model + full pipeline (Pretrain → SFT → LoRA → DPO → GRPO → Chat), tuned for Apple Silicon MPS.
- **Reference**: [shijingren265/pip-transformer](https://github.com/shijingren265/pip-transformer) — single-stage, from-scratch Llama-style decoder trained on TinyStories (pretraining only).

Short version: **PipTransformer is a single-stage pretraining showcase with a bigger, better-trained base model; your notebook is a smaller base model taken through the full post-training stack.** They optimize for different things.

## 1. Scope and pipeline

| | Your `toy_llm.ipynb` | `pip-transformer` |
|---|---|---|
| Goal | Learn the whole LLM lifecycle end-to-end | Train a clean Llama-style base LM |
| Stages | Pretrain → SFT → LoRA → DPO → GRPO → Chat | **Pretrain only** |
| Output | Base LM + instruction/preference/RL-tuned variants | Base LM that writes TinyStories |
| Extra files | `README.md`, `requirements.txt`, `LICENSE`, `docs/` | `README.md`, `requirements.txt`, `microgpt.py` (Karpathy's, unused), MIT license |
| Maturity | Git repo, MIT | 1 commit, 0 stars, MIT |
| Target HW | Apple Silicon / MPS, with bf16 fallback | Auto-selects MPS → CUDA → CPU |

## 2. Model architecture

| | Yours | PipTransformer |
|---|---|---|
| Parameters | **~12.9M** | **31,465,984** |
| Layers | 6 | 8 |
| Width `d_model` | 384 | 512 |
| Heads | 8 Q / **4 KV (GQA)** | 8 (MHA) |
| `head_dim` | 48 | 64 |
| SwiGLU hidden | 1024 | 1536 |
| Context | 256 | 512 |
| Vocab | 8192 ByteLevel BPE | 8192 ByteLevel BPE |
| RoPE | cos/sin + `rotate_half` | complex (`torch.polar`, `view_as_complex`) |
| Norm | RMSNorm + **per-head QK norm** | RMSNorm |
| KV cache | **Yes** (fast generation, used by GRPO) | No (recomputes full context each token) |
| Padding/attention mask | Yes (needed for SFT/DPO/GRPO) | No (contiguous streams only) |
| Tied embeddings / bias-free / pre-norm | Yes / Yes / Yes | Yes / Yes / Yes |

Both are Llama-family. Yours is ~2.4× smaller, uses GQA + KV cache, and is built to support padded, masked batches; PipTransformer is a straightforward MHA base LM.

## 3. Tokenizer and data

| | Yours | PipTransformer |
|---|---|---|
| Tokenizer corpus | 100k stories | `train[:50000]` |
| Specials | `<pad>`, `<bos>`, `<eos>`, `<|user|>`, `<|assistant|>` | `<|endoftext|>`, `<user>`, `<assistant>`, `<unk>` |
| `unk_token` | `None` | `<unk>` |
| Pretrain data | `roneneldan/TinyStories`, 100k | `train[:80000]` |
| Validation | None (held-out SFT loss at end) | `validation[:2000]`, 8 fixed val batches |
| Instruct data | `skeskinen/TinyStories-Instruct-hf` (20k SFT, 5k DPO, 100 GRPO) | None |
| DPO rejected | Synthesized corrupted story | N/A |
| GRPO reward | Heuristic (punctuation, length, 3-gram rep, keyword overlap, non-ASCII) | N/A |
| Cache | PyTorch `.pt` tensors | Flat `uint16` `.bin` + `np.memmap`, SHA-256 tokenizer fingerprint, `meta.json` |
| Cache invalidation | File existence + `FORCE` | Automatic (fingerprint + slice/version checks) |

PipTransformer's data pipeline is more robust/scalable (memmap, hash-validated cache). Yours is simpler but adds instruction/preference/RL datasets.

## 4. Training recipe

| | Yours (pretrain) | PipTransformer |
|---|---|---|
| Objective | Next-token CE (+ SFT/DPO/GRPO later) | Next-token CE only |
| Optimizer | AdamW | AdamW |
| LR | 3e-4 | **1e-3 → 1e-4** |
| Schedule | Warmup + cosine | Warmup 200 + cosine to 1e-4 |
| Batch × accum | 32 × 4 = 128 seq | 16 × 4 = 64 seq |
| Tokens / optimizer step | 32,768 | 32,768 (same!) |
| Optimizer steps | ~660 (1 epoch) | **2000** |
| Tokens seen | **~21.6M** | **~65.5M** |
| Epochs over data | 1 | ~3.8 |
| Precision | bf16 MPS, no scaler | bf16 MPS / fp16+scaler CUDA / fp32 CPU |
| Measured throughput | ~37.6k tok/s (your 4.59 it/s) | ~23–28k tok/s |
| Wall time | **~10 min** | **~45–50 min** |

Note: PipTransformer's README "Training tokens 17,404,117" is the **dataset** size; actual tokens seen = 2000 × 64 × 512 ≈ 65.5M. Your pretrain is faster per token because the model/context is smaller, but it sees ~3× fewer tokens and only 1 epoch.

## 5. Reported results

| | Yours | PipTransformer |
|---|---|---|
| Val loss / ppl | Not measured (pipeline validated end-to-end; no held-out eval yet) | **1.7293 / 5.64** |
| Val curve | Held-out SFT loss at the end | 3.01 @200 → 1.73 @2000 |
| Sample quality | Expected weak after 1 epoch | Coherent TinyStories sample |
| Downstream behavior | SFT/LoRA/DPO/GRPO/chat pipeline | None |

PipTransformer's base model is better because it is larger, has 2× context, and trains ~3× more tokens over ~4 epochs. Your 1-epoch pretrain will produce a noticeably weaker story generator; your value is the alignment pipeline on top.

## 6. Engineering features

| Feature | Yours | PipTransformer |
|---|---|---|
| Checkpoint/resume | Every 200 steps, atomic write, model+optimizer+position+config | Final checkpoint + resume section, weights+optimizer+config+tokenizer hash |
| Attention visualization | No | **Yes** (recomputes per-head attention, verifies causality) |
| Computation graph | No | Optional `torchviz` |
| SMOKE mode | **Yes** (synthetic 2-min end-to-end) | No |
| Idempotent stages | Yes (`RUN_UPTO`, `FORCE`) | Cache-based |
| KV-cache generation | **Yes** | No |
| Sampling | temperature, top-k, top-p, repetition penalty | temperature, top-k |
| Chat template | **Yes** | No |
| MPS hardening | `PYTORCH_ENABLE_MPS_FALLBACK`, no scaler, `num_workers=0` | bf16 autocast, no fallback flag |
| Loss plots | Yes (matplotlib) | Val loss table/curve in README |
| Sanity check | Forward/backward smoke loss | Explicit `≈ ln(8192) = 9.01` check |

## 7. Strengths and weaknesses

**PipTransformer**
- + Stronger base model, concrete val loss/ppl, robust token cache, attention inspection, clean single-purpose code.
- + Portable across MPS/CUDA/CPU, MIT licensed.
- − Pretraining only: no instruction tuning, no DPO/RL, no chat.
- − No KV cache (slow generation) and no padding mask (hard to add SFT without changes).
- − 31.5M/512 context is still a toy, and the repo is a single-commit personal project.

**Your notebook**
- + Full pipeline: SFT, LoRA, DPO, GRPO, chat, plus GQA + KV cache and padded-batch support.
- + SMOKE mode, idempotent stages, MPS-specific fixes, interactive chat.
- − Smaller and undertrained base (1 epoch, ~21.6M tokens), no validation split/perplexity.
- − Simpler cache (no fingerprinting), heuristic GRPO reward, GRPO is generation-bound and slow on MPS.
- − Not a general assistant; TinyStories only.

## 8. Which to use when

- **Want the best TinyStories base LM with reproducible metrics?** PipTransformer's recipe: 512 width, 8 layers, 512 context, 2000 steps, lr 1e-3→1e-4, ~65M tokens. Your 10-min run won't match it.
- **Want to learn/teach alignment (SFT → LoRA → DPO → GRPO)?** Your notebook is the better vehicle; PipTransformer has none of that.
- **Best of both:** use PipTransformer's model size/context and 2000-step recipe as the base, then bolt on your SFT/DPO/GRPO stages (you already have the padded-batch, KV-cache, and chat machinery). Also port its memmap+SHA cache and attention-inspection cells into your notebook.

## 9. To close the gap in your notebook

- Raise `CFG.pretrain_epochs` from 1 to ~4 (≈40 min) and/or increase `d_model`/`n_layers`/`max_seq_len` toward 512/8/512.
- Raise `pretrain_lr` toward 1e-3 if you scale up (your current 3e-4 is conservative for a small model).
- Add a real validation split + perplexity (PipTransformer evaluates every 200 steps on 8 fixed batches).
- Add the tokenizer-hash/memmap cache and the attention-inspection cell.

Bottom line: **PipTransformer = "train a good small base model"; your notebook = "show the entire post-training stack."** For story quality, PipTransformer wins; for understanding SFT/DPO/GRPO, yours wins.

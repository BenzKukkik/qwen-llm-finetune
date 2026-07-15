# qwen-llm-finetune

Fine-tuning pipeline for **Qwen2.5-7B-Instruct** to create a Thai-language persona chatbot using QLoRA on Kaggle (T4 GPU).

---

## Overview

This project fine-tunes Qwen2.5-7B-Instruct with a custom Thai-language dataset to produce a domain-specific chatbot. The pipeline covers synthetic dataset generation, cleaning/validation, QLoRA training, and interactive inference — all designed to run within Kaggle's free-tier GPU constraints (16 GB VRAM).

---

## Features

- **Synthetic dataset generation** — uses Qwen2.5-7B to generate Thai-language Q&A pairs across multiple categories
- **Dataset cleaning pipeline** — structure validation, length filtering, language ratio check, deduplication, and hallucination marker removal
- **QLoRA fine-tuning** — 4-bit quantization (NF4) + LoRA adapters, runnable on a single T4 GPU
- **Checkpoint resume** — supports resuming training from saved checkpoints via Kaggle Datasets
- **Interactive inference** — multi-turn conversation with sliding context window

---

## Tech Stack

| Component | Library / Tool |
|---|---|
| Base model | `Qwen/Qwen2.5-7B-Instruct` |
| Quantization | `bitsandbytes` (4-bit NF4) |
| Fine-tuning | `peft` (LoRA), `trl`, `transformers` |
| Dataset | `datasets` (HuggingFace) |
| Platform | Kaggle (T4 16 GB) |
| Language | Python |

---

## Project Structure

```
qwen-llm-finetune/
├── 0_dataset_generate.ipynb   # Synthetic dataset generation
├── 1_dataset_clean.ipynb      # Validation, dedup, train/val split
├── 2_train.ipynb              # QLoRA fine-tuning + checkpoint resume
├── 3_inference.ipynb          # Interactive multi-turn chat
└── README.md
```

---

## Pipeline

```
Qwen2.5-7B (generator)
        │
        ▼
Raw Dataset (.jsonl)          ← 0_dataset_generate.ipynb
        │
        ▼
Cleaned + Split Dataset       ← 1_dataset_clean.ipynb
  ├── train.jsonl (90%)
  └── val.jsonl   (10%)
        │
        ▼
QLoRA Fine-tuned Adapter      ← 2_train.ipynb
        │
        ▼
Interactive Chat              ← 3_inference.ipynb
```

---

## Training Configuration

| Parameter | Value |
|---|---|
| LoRA rank (r) | 16 |
| LoRA alpha | 32 |
| Target modules | q_proj, k_proj, v_proj, o_proj |
| Batch size | 2 |
| Gradient accumulation | 4 |
| Learning rate | 2e-4 |
| Max sequence length | 1024 |
| Epochs | 3 |
| Optimizer | paged_adamw_8bit |

---

## Dataset Categories

| Category | Proportion | Description |
|---|---|---|
| General Q&A | 35% | Everyday knowledge, health, tech, finance |
| Personal info | 25% | Persona identity and background |
| Work domain | 25% | Technical skills, career advice |
| Projects | 15% | Portfolio and project descriptions |

---

## Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/qwen-llm-finetune.git
cd qwen-llm-finetune
```

### 2. Set up Kaggle secrets

Add the following secret in your Kaggle notebook settings:

```
HUGGINGFACE_TOKEN = hf_xxxxxxxxxxxxxxxxxx
```

### 3. Run notebooks in order

```
0_dataset_generate → 1_dataset_clean → 2_train → 3_inference
```

### 4. Resume training from checkpoint (optional)

If training is interrupted, upload the `checkpoints/` folder as a Kaggle Dataset and update `CHECKPOINT_INPUT` path in `2_train.ipynb`.

---

## Requirements

```
transformers
peft
trl
bitsandbytes
accelerate
datasets
huggingface_hub
```

---

## Notes

- Training is designed for **Kaggle T4 (16 GB VRAM)**. For other environments, adjust `BATCH_SIZE` and `MAX_SEQ_LENGTH` accordingly.
- The pipeline uses **Thai language** as primary output. The language ratio filter in cleaning requires > 20% Thai characters per message.
- Eval loss monitoring is included — watch for overfitting after step 150+.

---

## License

MIT

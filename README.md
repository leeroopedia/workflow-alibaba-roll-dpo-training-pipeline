# DPO Training Pipeline

> Train language models to align with human preferences using Direct Preference Optimization — no reward model required.

## Overview

### What is this?

This pipeline trains a language model to prefer human-chosen responses over rejected ones using Direct Preference Optimization (DPO). Instead of training a separate reward model (as in RLHF), DPO directly optimizes the language model's policy from preference pairs, making alignment simpler and more stable.

### Why use this?

Traditional RLHF requires training a reward model and then running reinforcement learning — a complex, unstable multi-stage process. DPO collapses this into a single supervised-learning-style objective that is:
- **Simpler**: One training stage instead of three (reward model + RL + policy).
- **More stable**: No RL instabilities, mode collapse, or reward hacking.
- **Equivalent**: Provably optimizes the same objective as RLHF under the Bradley-Terry preference model.

### When to use this?

Use this pipeline when you have:
- A base or instruction-tuned language model you want to align
- A dataset of prompts with paired **chosen** (preferred) and **rejected** responses
- A preference for offline alignment (no online generation during training)

**Example use cases:**
- Aligning a chat model using human preference annotations
- Post-training with AI feedback (e.g., GPT-4 as annotator)
- Fine-tuning models to follow instructions more faithfully
- Reducing harmful or low-quality outputs via preference learning

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.1+ with CUDA support (GPU recommended)
- 1+ NVIDIA GPUs with sufficient VRAM for your model size
  - 3B model: ~24 GB (for both policy + reference)
  - 7B model: ~48 GB or use multi-GPU

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-alibaba-roll-dpo-training-pipeline.git
cd workflow-alibaba-roll-dpo-training-pipeline
pip install -r requirements.txt
```

### Prepare Your Data

Create a JSON file with preference pairs:

```json
[
  {
    "instruction": "Explain quantum computing in simple terms.",
    "chosen": "Quantum computing uses quantum bits that can be 0 and 1 simultaneously...",
    "rejected": "Quantum computing is a type of computing that uses quantum mechanics..."
  }
]
```

### Basic Usage

```bash
python scripts/train.py --config config/default.yaml \
    --train_files data/preference_data.json \
    --model_name_or_path Qwen/Qwen2.5-3B-Instruct
```

---

## Project Structure

```
workflow-alibaba-roll-dpo-training-pipeline/
├── README.md
├── requirements.txt
├── setup.py
├── config/
│   ├── default.yaml              # Default training configuration
│   └── experiments/
│       └── ipo_example.yaml      # IPO variant experiment config
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py            # Dataset loading and tokenization
│   │   └── collator.py           # DPO-specific batch collation
│   ├── models/
│   │   ├── __init__.py
│   │   └── model_loader.py       # Model and tokenizer loading
│   ├── training/
│   │   ├── __init__.py
│   │   ├── dpo_loss.py           # DPO/IPO/cDPO loss functions
│   │   └── trainer.py            # Training loop orchestration
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML config loading
│       └── helpers.py            # Seed and misc utilities
├── scripts/
│   ├── train.py                  # Main training entry point
│   └── evaluate.py               # Evaluation script
└── tests/
    ├── __init__.py
    ├── test_dpo_loss.py          # Loss function tests
    └── test_data.py              # Data collation tests
```

**Why this structure?** This follows standard ML training project conventions:
- `src/` separates library code from scripts, organized by responsibility (data, models, training, utils)
- `config/` keeps hyperparameters out of code, with an `experiments/` subdirectory for variants
- `scripts/` provides clear entry points with CLI argument parsing
- `tests/` ensures correctness of core components (loss functions, data processing)

---

## Configuration

All training parameters are controlled via YAML config files. You can override any parameter from the command line.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `dpo.beta` | KL constraint strength — controls how far the policy can deviate from the reference model | `0.1` |
| `dpo.ipo` | Use IPO (Identity Preference Optimization) variant with squared loss | `false` |
| `dpo.label_smoothing` | Conservative DPO label smoothing for noisy annotations | `0.0` |
| `training.learning_rate` | Learning rate (should be low for alignment, e.g., 1e-6) | `1.0e-6` |
| `training.train_batch_size` | Number of preference pairs per batch | `16` |
| `training.num_epochs` | Number of training epochs | `3` |
| `training.max_steps` | Maximum training steps (-1 = use epochs) | `-1` |
| `data.max_length` | Maximum sequence length in tokens | `512` |
| `data.chosen_key` | JSON key for preferred responses | `"chosen"` |
| `data.rejected_key` | JSON key for rejected responses | `"rejected"` |
| `checkpoint.save_steps` | Save a checkpoint every N steps | `500` |

### CLI Overrides

```bash
# Override beta and use IPO
python scripts/train.py --config config/default.yaml --beta 0.2 --ipo

# Custom learning rate and epochs
python scripts/train.py --config config/default.yaml --learning_rate 5e-7 --num_epochs 5

# Different model
python scripts/train.py --config config/default.yaml \
    --model_name_or_path meta-llama/Llama-3-8B-Instruct
```

---

## Detailed Usage

### Step-by-Step Guide

The DPO training pipeline follows these steps:

1. **Configuration**: Load YAML config and apply CLI overrides
2. **Model Loading**: Load both the policy model (to be trained) and a frozen reference model (same initial weights)
3. **Dataset Preparation**: Tokenize preference pairs into chosen/rejected sequences with prompt masking
4. **Reference Log Probs**: For each batch, compute log probabilities under the frozen reference model
5. **DPO Loss & Update**: Compute the DPO loss comparing policy vs reference log-probability ratios, then update the policy
6. **Validation & Checkpointing**: Periodically evaluate on held-out data and save checkpoints

### Loss Variants

| Variant | Flag | Description |
|---------|------|-------------|
| **Standard DPO** | (default) | `-log(sigmoid(beta * (pi_logratios - ref_logratios)))` |
| **IPO** | `--ipo` | Squared hinge loss: `(logits - 1/(2*beta))^2` — can be more stable |
| **Conservative DPO** | `--label_smoothing 0.1` | Handles noisy preference labels by smoothing the binary signal |

### Evaluating a Checkpoint

```bash
python scripts/evaluate.py \
    --config config/default.yaml \
    --checkpoint output/checkpoint-500 \
    --eval_files data/val_preferences.json \
    --output_file results/eval_results.json
```

### Data Format

The pipeline expects JSON files where each entry has:
- A prompt field (default key: `"instruction"`)
- A preferred response (default key: `"chosen"`)
- A rejected response (default key: `"rejected"`)

```json
[
  {
    "instruction": "Write a haiku about programming.",
    "chosen": "Lines of code cascade\nLogic flows through silicon\nBugs become features",
    "rejected": "Programming is writing code on computers to make them do things."
  }
]
```

You can customize the field names via `data.chosen_key`, `data.rejected_key`, and `data.prompt_key` in the config.

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

- Python 3.10+ with type hints on all function signatures
- Docstrings follow Google style (Args, Returns, Raises)
- Line length: 119 characters
- PEP 8 naming conventions

---

## References

- [Direct Preference Optimization (Rafailov et al., 2023)](https://arxiv.org/abs/2305.18290) — Original DPO paper
- [Identity Preference Optimization (Azar et al., 2023)](https://arxiv.org/abs/2310.12036) — IPO variant
- [Conservative DPO (Mitchell, 2023)](https://ericmitchell.ai/cdpo.pdf) — Label smoothing for DPO
- [Alibaba ROLL Framework](https://github.com/alibaba/ROLL) — Source distributed RL framework for LLMs

---

## License

This project is provided under the Apache License 2.0.

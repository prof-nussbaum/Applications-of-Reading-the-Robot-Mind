# Reading the Robot Mind(R) -- Code Examples

Companion code for *Applications of Reading the Robot Mind(R)*
by Paul Alton Nussbaum, PhD (2026). ISBN: 9798251806519

Code and experiments for reading a neural network's internal states and
showing what they hold, in the words and pictures a subject expert already uses.

New here? Start with [the secret-code experiment](ai-rtrm-experiments/neuralese/START-HERE/).

## Latest news

- 2026-12-27: [Neuralese](ai-rtrm-experiments/neuralese/START-HERE/) — secret code read anyway; experiment-first folders, each with layperson page, records, and runner (01-09 and limits).
- 2026-12-05: [Reversal curse](ai-rtrm-experiments/reversal-curse/START-HERE/) — paper v11, reversal-only.
- 2026-12-05: [Other studies](ai-rtrm-experiments/other-studies/) — settled work, reported as run.

---

## What is RTRM?

A "Reading the Robot Mind" (RTRM) system takes the internal activation states
of a trained neural network and attempts to reconstruct a best-effort approximation
of the original input. Reconstructions are presented in the format the domain
expert already uses: audio for audio classifiers, images for vision models, etc.

RTRM is a diagnostic tool. Results are exploratory, not prescriptive.
The reconstructions are imperfect by design -- that imperfection is informative.

---

## Covered Architectures & Datasets

| Example | Architecture | Dataset(s) | Methods |
|---------|--------------|------------|---------|
| `MLP (Brute force autoencoder and patch method)/` | MLP (2D) | Synthetic (generated) | Brute Force, Patch, Autoencoder |
| (bird calls: see Datasets.md) | CNN -- Bird Calls | CLEF 2023 audio dataset | Brute Force, Patch, Autoencoder |
| `YOLO (autoencoder and brute force)/` and `YOLO (patch method)/` | YOLOv5s | COCO val2017 (5,000 images) | Brute Force, Patch, Autoencoder |
| `VLA (autoencoder patch brute force and PCA)/` | VLA model | CIFAR-10 training split | Brute Force, Patch, Autoencoder |
| `GPT-2 (autoencoder and brute force)/` | GPT-2 Small | WikiText-2 (2,000 samples) | Brute Force, Autoencoder |
| `ViT (autoencoder is co-trained)/` | Vision Transformer | MNIST | Autoencoder |

See [Datasets.md](Datasets.md) for full download instructions, licenses, and loading details.

---

## The Three Methods

### Method 1 -- Brute Force (Cosine Similarity)

Record activations from a subset of training examples. For a probe input,
measure cosine similarity between its activations and the subset at each layer.
High-similarity examples form an "equivalence class."

### Method 2 -- Patch (Pseudo-Inverse / Linear Approximation)

Build cumulative patches by propagating weight matrices backward through the
network, ignoring biases and activation functions. Lightweight; no retraining.

### Method 3 -- Trained Autoencoder (Learned Inverse)

Train a separate decoder for each layer. Maps activations back to the original
input space. More expensive, but can recover nonlinearly encoded information.

---

## Requirements

- Python 3.9+
- PyTorch with CUDA (tested: NVIDIA GeForce RTX 4070 Laptop GPU, 8GB VRAM)
- Each example folder's README lists the packages it needs

All examples run on a consumer gaming laptop.

---

## Quick Start

```bash
git clone https://github.com/prof-nussbaum/Applications-of-Reading-the-Robot-Mind
cd Applications-of-Reading-the-Robot-Mind/"MLP (Brute force autoencoder and patch method)"
python rtrm_mlp_demo.py
```

Start with the MLP example -- it uses synthetic 2D data (nothing to download)
and makes all three methods easy to visualize and compare. For the secret-code
experiment, start with [experiment 01](ai-rtrm-experiments/neuralese/experiments/01-secret-code-story/) and its runner instructions instead.

---

## Dataset Downloads

Most datasets download automatically on first run:

- CIFAR-10 -- torchvision (~170 MB, auto-download)
- MNIST -- torchvision (auto-download)
- WikiText-2 -- HuggingFace datasets (auto-download)
- COCO val2017 -- manual download required (~1 GB); see [Datasets.md](Datasets.md)

---

## Book & Reference

*Applications of Reading the Robot Mind(R)* -- Paul Alton Nussbaum, PhD
ISBN: 9798251806519 | First Edition, 2026

[Buy the book on Amazon](https://www.amazon.com/Applications-Reading-Robot-Mind-Nussbaum/dp/B0GSKYSDL1)

Follow-up studies since publication: [ai-rtrm-experiments/](ai-rtrm-experiments/) — new experiments with layperson restatements, starting with the secret-code experiment.

---

## Trademark

"Reading the Robot Mind" is a registered trademark of Paul A. Nussbaum, PhD.

NOTE: "Reading the Robot Mind" is a Registered Trademark of Paul A Nussbaum.

Use of this software and vibe coding prompts is therefore permitted if the following conditions are met:

1. You buy a copy of "Applications of Reading the Robot Mind" book for every member of your development team.
2. You adhere to the definition of a Reading the Robot Mind System as described in the book, to your best ability.

Pretty reasonable trademark usage policy - I hope you think it's reasonable as well.

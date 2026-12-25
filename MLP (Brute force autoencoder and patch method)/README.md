# RTRM on a simple MLP (start here)

Companion example for *Applications of Reading the Robot Mind(R)* by
Paul Alton Nussbaum, PhD (ISBN 9798251806519).

## What this shows

The gentlest example: a small network on synthetic 2D data (nothing to download), read three ways -- cosine matching, patch reconstruction, and a trained decoder -- so you can see information collapse into equivalence classes as depth grows.

## Run it

From the repository root:

```bash
cd "MLP (Brute force autoencoder and patch method)"
python rtrm_mlp_demo.py
```

Needs: Python 3.9+, PyTorch, numpy, matplotlib. The book examples were tested on a
consumer gaming laptop (NVIDIA GeForce RTX 4070 Laptop GPU, 8 GB VRAM);
it runs on CPU.

## What you should see

The progression pictures this folder already contains, e.g. `01_original_data_baseline.png` through the layer-4 method comparisons.

## If it differs

Check the dataset download finished, then compare the pictures this
folder already contains. This is the top README's Quick Start example.

Terms of use: [Trademark section of the top README](../README.md#trademark).

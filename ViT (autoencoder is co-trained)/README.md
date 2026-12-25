# RTRM on a Vision Transformer (MNIST)

Companion example for *Applications of Reading the Robot Mind(R)* by
Paul Alton Nussbaum, PhD (ISBN 9798251806519).

## What this shows

Three models compared: a flawed narrow architecture without RTRM, the same with RTRM decoders showing the information loss, and a fixed architecture whose reconstructions improve. Data: MNIST, downloaded automatically.

## Run it

From the repository root:

```bash
cd "ViT (autoencoder is co-trained)"
python rtrm_vit.py
```

Needs: Python 3.9+, PyTorch, torchvision, matplotlib, tqdm. The book examples were tested on a
consumer gaming laptop (NVIDIA GeForce RTX 4070 Laptop GPU, 8 GB VRAM);
a GPU helps; CPU is possible but slower.

## What you should see

Training-history and reconstruction pictures like `model_a_reconstructions.png`, `model_b_reconstructions.png`, `model_c_reconstructions.png`, and `model_comparison.png` in this folder.

## If it differs

Check the dataset download finished, then compare the pictures this
folder already contains. Command checked against the script, not re-run end to end for this page.

Terms of use: [Trademark section of the top README](../README.md#trademark).

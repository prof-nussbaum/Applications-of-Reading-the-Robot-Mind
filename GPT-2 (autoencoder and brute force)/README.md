# RTRM on GPT-2 (text)

Companion example for *Applications of Reading the Robot Mind(R)* by
Paul Alton Nussbaum, PhD (ISBN 9798251806519).

## What this shows

How much of a sentence survives inside GPT-2, layer by layer: trained decoders turn each layer's internal state back into text, and cosine matching finds library sentences with similar states. Data: WikiText-2, downloaded automatically on first run.

## Run it

From the repository root:

```bash
cd "GPT-2 (autoencoder and brute force)"
python rtrm_example.py
```

Needs: Python 3.9+, PyTorch, numpy, matplotlib, tqdm, HuggingFace `datasets` and `transformers`. The book examples were tested on a
consumer gaming laptop (NVIDIA GeForce RTX 4070 Laptop GPU, 8 GB VRAM);
a GPU is strongly recommended; CPU runs are slow.

## What you should see

Layer-wise text reconstructions and visualizations, plus trained decoder weights under `rtrm_models/`.

## If it differs

Check the dataset download finished, then compare the pictures this
folder already contains. This README's command was checked against the script, not re-run end to end for this page; report a failure with the exact error.

Terms of use: [Trademark section of the top README](../README.md#trademark).

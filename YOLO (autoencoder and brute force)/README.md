# RTRM on YOLOv5s (decoder + cosine matching)

Companion example for *Applications of Reading the Robot Mind(R)* by
Paul Alton Nussbaum, PhD (ISBN 9798251806519).

## What this shows

Reading a YOLOv5s object detector layer by layer on COCO val2017 images: trained decoders and cosine matching reconstruct what each layer retained. COCO is a manual download (about 1 GB); see [Datasets.md](../Datasets.md).

## Run it

From the repository root:

```bash
cd "YOLO (autoencoder and brute force)"
python RTRM_for_YOLO_AE_BruteForce.py
```

Needs: Python 3.9+, PyTorch, torchvision, matplotlib, Pillow, tqdm. The book examples were tested on a
consumer gaming laptop (NVIDIA GeForce RTX 4070 Laptop GPU, 8 GB VRAM);
a CUDA GPU is expected (the script picks CUDA when present).

## What you should see

Reconstruction figures per layer and decoder checkpoints under `ae_checkpoints/`.

## If it differs

Check the dataset download finished, then compare the pictures this
folder already contains. Command checked against the script, not re-run end to end for this page.

Terms of use: [Trademark section of the top README](../README.md#trademark).

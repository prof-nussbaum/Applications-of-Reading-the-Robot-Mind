# RTRM on YOLOv5s (patch method)

Companion example for *Applications of Reading the Robot Mind(R)* by
Paul Alton Nussbaum, PhD (ISBN 9798251806519).

## What this shows

The same detector read by the patch method: weight matrices propagated backward to reconstruct the input, including reconstruction from the actual detection-head neurons that fired, with bounding boxes drawn. COCO val2017 manual download; see [Datasets.md](../Datasets.md).

## Run it

From the repository root:

```bash
cd "YOLO (patch method)"
python RTRM_for_YOLO_Patch.py
```

Needs: Python 3.9+, PyTorch, matplotlib, Pillow, opencv-python (`cv2`), and ultralytics (it loads `yolov5s.pt`, downloaded on first run). The book examples were tested on a
consumer gaming laptop (NVIDIA GeForce RTX 4070 Laptop GPU, 8 GB VRAM);
a CUDA GPU is expected.

## What you should see

Side-by-side reconstruction figures with detection boxes, like the images in this folder.

## If it differs

Check the dataset download finished, then compare the pictures this
folder already contains. Command checked against the script, not re-run end to end for this page.

Terms of use: [Trademark section of the top README](../README.md#trademark).

# 🛩️ Soaring Skies — Autopilot & Imaging (Group 1)

Machine learning pipeline for aerial image recognition built for the **Soaring Skies 2025–2026** competition. The system detects geometric shapes in images and classifies the letter inside each shape using a two-stage YOLO-based approach.

---

## Overview

This project tackles a two-part computer vision challenge:

1. **Shape Detection** — A fine-tuned YOLOv8 object detector identifies geometric shapes (pentagon, rectangle, hexagon, triangle, cross, square, semi-circle, octagon, quarter circle) in aerial imagery.
2. **Letter Classification** — A second YOLOv8 classifier then reads the letter printed inside each detected shape, constrained by a shape-to-letter mapping to improve accuracy.

The two models run sequentially and memory-efficiently: the detector is fully unloaded from GPU/RAM before the classifier is loaded, keeping resource usage low even on machines with limited VRAM.

---

## Repository Structure

```
Soaring-Skies-Machine-Learning/
│
├── combined_predict.py       # Main inference pipeline (detect → classify → annotate)
├── train_bg.py               # Training script for the shape detector
├── train_classifier.py       # Training script for the letter classifier
├── testing.py                # Standalone testing utilities
│
├── dataset_bg/               # Shape detection dataset (YOLO format)
├── classifier_dataset/       # Letter classification dataset
├── test_images/              # Input images for inference
├── combined_predictions/     # Annotated output images
├── saved_crops/              # Cropped shape regions from detector output
├── runs/                     # Training run logs and saved model weights
│
├── yolo26n.pt                # Base YOLO model (detection)
├── yolo26n-cls.pt            # Base YOLO model (classification)
│
├── Initial Hue/              # Early experiment files
├── Original/                 # Original baseline files
└── .gitignore
```

---

## Shape-to-Letter Mapping

The classifier is constrained so that only valid letters are considered for each shape, reducing misclassification:

| Shape | Allowed Letter(s) |
|---|---|
| Pentagon | M |
| Rectangle | Y |
| Hexagon | F |
| Triangle | X |
| Cross | H or E |
| Square | V |
| Semi Circle | B |
| Octagon | S |
| Quarter Circle | U |

**Cross special case:** Since a Cross can be either H or E and two crosses may appear in the same image, the pipeline applies a confidence-based rule to ensure one is labeled H and the other E rather than both defaulting to the same letter.

---

## How to Run

### 1. Install dependencies

```bash
pip install ultralytics opencv-python torch
```

### 2. Train the shape detector

```bash
python train_bg.py
```

Trains on `dataset_bg/data.yaml` for 50 epochs at 640px image size using GPU (device 0).

### 3. Train the letter classifier

```bash
python train_classifier.py
```

### 4. Run combined inference

```bash
python combined_predict.py
```

Place your test images in the `test_images/` folder. Annotated results will be saved to `combined_predictions/`.

---

## Output

Each output image is annotated with bounding boxes and labels in the format:

```
ShapeName: Letter (confidence)
```

Console output logs detection and classification confidence for every image.

---

## Tech Stack

- **Python 3.x**
- **Ultralytics YOLOv8** — object detection and image classification
- **OpenCV** — image loading, annotation, and saving
- **PyTorch** — model backend and GPU memory management

---

## Team

Soaring Skies 2025–2026 | Group 1

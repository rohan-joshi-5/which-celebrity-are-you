# 🎬 Celebrity Lookalike Finder

A deep learning project that tells you which celebrity/actor you look most like. Upload a face photo and get your top 3 matches with confidence scores.


---

## Project Structure

```
celebrity-lookalike/
├── data/                       # Your training images (one folder per actor)
│   ├── Tom_Hanks/
│   │   ├── img1.jpg
│   │   └── ...
│   ├── Scarlett_Johansson/
│   └── ...
├── train.py                    # Train the model on your dataset
├── app.py                      # Launch the Gradio web app
├── class_names.json            # Auto-generated after training
└── celebrity_weights.pth       # Auto-generated after training
```

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/rohan-joshi-5/which-celebrity-are-you.git
```

### 2. Install dependencies

```bash
pip install torch torchvision gradio
```

> Tested with Python 3.9+. GPU (CUDA) or Apple Silicon (MPS) will significantly speed up training, but CPU works too.

### 3. Prepare your dataset

Create a `data/` folder. Inside it, create one subfolder per actor named with underscores, and put that actor's photos inside:

```
data/
├── Robert_Downey_Jr/
│   ├── photo1.jpg
│   ├── photo2.jpg
│   └── ...
├── Deepika_Padukone/
│   └── ...
```

**Tips for better accuracy:**
- Use 50–200 images per actor
- Use clear, front-facing photos where possible
- Avoid heavily filtered or low-resolution images
- More actors = harder classification, so use more images per actor

---

## Training

```bash
python train.py
```

This will:
- Auto-detect your GPU/CPU
- Train for 80 epochs with validation accuracy printed each epoch
- Save `class_names.json` and `celebrity_weights.pth` when done

Training time depends on your hardware and dataset size. On a GPU, expect a few minutes. On CPU, it may take significantly longer.

---

## Running the App

```bash
python app.py
```

Opens a Gradio web interface in your browser. Upload a face photo and see your top 3 celebrity matches with confidence percentages.

> If confidence is below **40%**, the app will warn you — try a clearer, front-facing photo.

---

## Model Architecture

| Component | Detail |
|---|---|
| Base model | ResNet-18 (pretrained on ImageNet) |
| Frozen layers | `layer1`, `layer2` |
| Fine-tuned layers | `layer3`, `layer4` |
| Classification head | Linear(512) → ReLU → Dropout(0.5) → Linear(num_classes) |
| Loss function | CrossEntropyLoss |
| Optimizer | Adam with differential learning rates |
| LR Scheduler | ReduceLROnPlateau (patience=3) |

---

## Requirements

```
torch
torchvision
gradio
```

---

## Notes

- The model only recognizes actors present in your `data/` folder — it cannot identify celebrities outside that set
- For best results, use the same type of photo for training and inference (lighting, angle, resolution)
- `class_names.json` and `celebrity_weights.pth` are generated locally and are not included in this repo (they can be large)

---

# Dog and Cat Image Recognizer (PyTorch Transfer Learning)

A binary image classification pipeline built with PyTorch using transfer learning on a pre-trained **ResNet-18** backbone.

## Architecture & Training Details
- **Base Model:** ResNet-18 (pre-trained on ImageNet-1K, `11,176,512` frozen parameters)
- **Classification Head:** Custom `nn.Linear(512, 2)` layer (`1,026` trainable parameters)
- **Dataset:** Microsoft PetImages (~25,000 images, 80/20 train/validation split)
- **Optimizer & Loss:** Adam (`lr=0.001`) with Cross-Entropy Loss
- **Peak Validation Accuracy:** **97.90%** (trained for 3 epochs)

## Project Structure
- `clean_data.py` — Scans and removes corrupted/truncated image files from the dataset.
- `train.py` — Builds data transforms/loaders, freezes the ResNet-18 base, trains the custom head, and exports weights.
- `predict.py` — Loads `cat_dog_resnet18.pth` to classify new images with Softmax confidence scores.
- `cat_dog_resnet18.pth` — Saved model state dictionary.

## Quickstart
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
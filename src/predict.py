"""Classify a single photo with a trained checkpoint.

    python src/predict.py --weights weights/resnet18_ft_seed42.pt --image my_photo.jpg
"""
import argparse

import torch

from config import CLASSES
from data import get_transform, load_rgb
from evaluate import load_checkpoint
from utils import get_device


@torch.no_grad()
def predict(image_path, weights):
    device = get_device()
    model, _ = load_checkpoint(weights, device)
    x = get_transform(train=False, augment=False)(load_rgb(image_path)).unsqueeze(0).to(device)
    probs = torch.softmax(model(x), dim=1)[0].cpu()
    return CLASSES[int(probs.argmax())], {c: round(float(p), 4) for c, p in zip(CLASSES, probs)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--image", required=True)
    a = ap.parse_args()
    label, probs = predict(a.image, a.weights)
    print(f"Prediction: {label}")
    for c, p in sorted(probs.items(), key=lambda kv: -kv[1]):
        print(f"  {c:7s} {p:.3f}")

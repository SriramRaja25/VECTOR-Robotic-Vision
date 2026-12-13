"""Shared image processing/model functions for VECTOR."""
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from torchvision import datasets, transforms

CLASSES = ('book', 'bottle', 'cup', 'phone')
SIZE = 128

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def preprocessing(training=False):
    steps = [transforms.Resize((SIZE, SIZE))]
    if training:
        steps += [transforms.ColorJitter(brightness=0.15, contrast=0.15),
                  transforms.RandomRotation(8)]
    steps += [transforms.ToTensor(),
              transforms.Normalize([0.5]*3, [0.5]*3)]
    return transforms.Compose(steps)


def load_folder(path, training=False):
    folder = datasets.ImageFolder(str(path), transform=preprocessing(training))
    if tuple(folder.classes) != CLASSES:
        raise ValueError(f'Expected {CLASSES} in {path}; got {folder.classes}')
    return folder


class SmallCNN(nn.Module):
    def __init__(self, classes=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.classifier = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.2),
                                        nn.Linear(64, classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def load_cnn(checkpoint, device):
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    if tuple(saved['classes']) != CLASSES:
        raise ValueError('Checkpoint class labels do not match this version.')
    model = SmallCNN(len(CLASSES)).to(device)
    model.load_state_dict(saved['model_state'])
    model.eval()
    return model

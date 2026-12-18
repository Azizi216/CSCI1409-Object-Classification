"""The three models compared in the project.

A. SimpleCNN          - trained from scratch (random initialisation)
B. resnet18_ft        - ImageNet-pretrained ResNet18, ALL layers fine-tuned
C. resnet18_frozen    - ImageNet-pretrained ResNet18 as a fixed feature extractor;
                        only the new 4-class linear layer is trained
"""
import torch.nn as nn
from torchvision import models

from config import NUM_CLASSES


def conv_block(c_in, c_out):
    """Conv(3x3) -> BatchNorm -> ReLU -> MaxPool(2x2): halves height and width."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    """4 convolutional blocks + global average pooling + dropout + linear classifier.

    Shapes for a 224x224 input:
      3x224x224 -> 32x112x112 -> 64x56x56 -> 128x28x28 -> 256x14x14
      -> global average pool -> 256 -> dropout(0.5) -> 4 logits
    About 0.39 M parameters (ResNet18 has about 11.2 M).
    """

    def __init__(self, num_classes=NUM_CLASSES, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32), conv_block(32, 64), conv_block(64, 128), conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def _resnet18(pretrained: bool):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.resnet18(weights=weights)
    net.fc = nn.Linear(net.fc.in_features, NUM_CLASSES)  # 512 -> 4, replaces 512 -> 1000
    return net


class FrozenResNet18(nn.Module):
    """ResNet18 with every pretrained weight frozen; only `fc` learns.

    BatchNorm layers are kept in eval mode during training so their ImageNet
    running statistics are not overwritten by our small dataset.
    """

    def __init__(self, pretrained=True):
        super().__init__()
        self.net = _resnet18(pretrained)
        for name, p in self.net.named_parameters():
            p.requires_grad = name.startswith("fc.")

    def train(self, mode=True):
        super().train(mode)
        self.net.eval()
        self.net.fc.train(mode)
        return self

    def forward(self, x):
        return self.net(x)


def build_model(name: str, pretrained: bool = True):
    if name == "cnn":
        return SimpleCNN()
    if name == "resnet18_ft":
        return _resnet18(pretrained)
    if name == "resnet18_frozen":
        return FrozenResNet18(pretrained)
    raise ValueError(f"unknown model {name}")


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

# Model architectures

The code is in `src/models.py`. Trained checkpoints go in `weights/`.
Parameter counts below were printed by `src/train.py` (`count_params`).

| Name | Start weights | What is trained | Parameters (total / trainable) |
|---|---|---|---|
| `cnn` (SimpleCNN) | random | everything | 389,924 / 389,924 |
| `resnet18_ft` | ImageNet (IMAGENET1K_V1) | everything | 11,178,564 / 11,178,564 |
| `resnet18_frozen` | ImageNet (IMAGENET1K_V1) | only the new `fc` layer | 11,178,564 / 2,052 |

## SimpleCNN (trained from scratch)

```
input 3x224x224
block 1: Conv3x3(3->32)   + BatchNorm + ReLU + MaxPool2  -> 32x112x112
block 2: Conv3x3(32->64)  + BatchNorm + ReLU + MaxPool2  -> 64x56x56
block 3: Conv3x3(64->128) + BatchNorm + ReLU + MaxPool2  -> 128x28x28
block 4: Conv3x3(128->256)+ BatchNorm + ReLU + MaxPool2  -> 256x14x14
GlobalAveragePool -> 256 -> Dropout(0.5) -> Linear(256->4) -> 4 logits
```

Why this design:
- **3x3 convolutions** stacked: small kernels, few weights, receptive field grows with depth.
- **Channels double while size halves**: keeps computation roughly balanced per block.
- **BatchNorm**: stabilises training from random weights, allows lr = 1e-3.
- **Global average pooling instead of a big fully-connected layer**: 256 inputs to the
  classifier instead of 256x14x14 = 50,176, so far fewer parameters and less overfitting.
- **Dropout 0.5**: regularisation on the only fully-connected layer.

## ResNet18 fine-tuned
torchvision ResNet18 with ImageNet weights; the 1000-class `fc` layer is replaced by
`Linear(512, 4)`. All 11.2 M weights are updated with a small lr (1e-4) so the
pretrained features are adapted gently instead of destroyed.

## ResNet18 frozen (feature extractor)
Same network, but every pretrained weight has `requires_grad = False` and BatchNorm layers
stay in eval mode. Only `Linear(512, 4)` (2,052 weights) is trained, with lr = 1e-3.
This is equivalent to logistic regression on fixed 512-dimensional ImageNet features.

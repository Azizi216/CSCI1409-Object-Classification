"""Datasets, transforms and data loaders."""
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader
from torchvision import datasets, transforms as T

from config import CLASSES, IMG_SIZE, MEAN, STD
from utils import seed_worker

PAD_FILL = tuple(int(255 * m) for m in MEAN)


class PadToSquare:
    """Pad the shorter side so the image becomes square, without cropping.

    Phone photos are 3:4 and a pen often spans the whole height; a centre crop
    would cut it. Padding keeps the full object and does not distort its shape.
    """

    def __call__(self, img):
        w, h = img.size
        s = max(w, h)
        left, top = (s - w) // 2, (s - h) // 2
        return ImageOps.expand(img, (left, top, s - w - left, s - h - top), fill=PAD_FILL)


def load_rgb(path):
    """Open an image, apply the EXIF rotation from the phone, convert to RGB."""
    with open(path, "rb") as f:
        img = Image.open(f)
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")


def get_transform(train: bool, augment: bool):
    if train and augment:
        return T.Compose([
            PadToSquare(),
            T.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(15, fill=PAD_FILL),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ])
    # validation, test and the no-augmentation ablation all use this
    return T.Compose([
        PadToSquare(),
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def image_folder(root, transform):
    ds = datasets.ImageFolder(str(root), transform=transform, loader=load_rgb)
    assert ds.classes == CLASSES, f"{root}: found classes {ds.classes}, expected {CLASSES}"
    return ds


def make_loader(ds, batch_size, shuffle, seed, num_workers=2):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      worker_init_fn=seed_worker, generator=g,
                      pin_memory=torch.cuda.is_available())

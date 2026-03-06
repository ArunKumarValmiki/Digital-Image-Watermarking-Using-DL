### 1. Importing Required Libraries

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torchvision.datasets import MNIST
from torchvision.models import vgg16
from PIL import Image, ImageFilter,ImageOps
import matplotlib.pyplot as plt
import numpy as np
import os
import random
import io
from skimage.metrics import structural_similarity as ssim


### 2️. DOWNLOAD DATASET

!wget -nc https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz
!tar -xzf images.tar.gz

### 3️. DATASET CLASS

class WatermarkDataset(Dataset):
    def __init__(self, image_dir, max_samples=2000):
        self.images = sorted([f for f in os.listdir(image_dir) if f.endswith(".jpg")])
        self.image_dir = image_dir

        self.cover_transform = T.Compose([
            T.Resize((128, 128)),
            T.ToTensor()
        ])

        self.mnist = MNIST(
            root="./data",
            train=True,
            download=True,
            transform=T.ToTensor()
        )

        self.max_samples = min(
            max_samples,
            len(self.images),
            len(self.mnist)
        )

    def __len__(self):
        return self.max_samples

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        cover = Image.open(img_path).convert("RGB")
        cover = self.cover_transform(cover)

        wm, _ = self.mnist[idx]

        return cover, wm


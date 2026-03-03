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


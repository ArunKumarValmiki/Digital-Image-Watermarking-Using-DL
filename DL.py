# =========================
# 1. Imports and Device
# =========================

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision.datasets import MNIST
from sklearn.model_selection import train_test_split
from skimage.metrics import structural_similarity as ssim
import torchvision.transforms as T
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import os
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# =========================
# 2. Download Cover Dataset
# =========================

!wget https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz
!tar -xzf images.tar.gz

# =========================
# 3. Custom Cover Dataset
# =========================

class PetsDataset(Dataset):
    def __init__(self, root, transform):
        self.files = [f for f in os.listdir(root) if f.endswith(".jpg")]
        self.root = root
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.root, self.files[idx])).convert("RGB")
        return self.transform(img)

cover_tf = T.Compose([
    T.Resize((128,128)),
    T.ToTensor()
])

wm_tf = T.Compose([
    T.Resize((32,32)),
    T.Grayscale(num_output_channels=3),
    T.ToTensor()
])

# =========================
# 5. Dataset Loading
# =========================

cover_ds = Subset(PetsDataset("images", cover_tf), range(2000))

wm_ds = Subset(
    MNIST("./data", train=True, download=True, transform=wm_tf),
    range(2000)
)

# =========================
# 6. Train-Test Split
# =========================

indices = list(range(len(cover_ds)))

train_idx, test_idx = train_test_split(
    indices,
    test_size=0.2,
    shuffle=True
)

cover_train = Subset(cover_ds, train_idx)
cover_test  = Subset(cover_ds, test_idx)

wm_train = Subset(wm_ds, train_idx)
wm_test  = Subset(wm_ds, test_idx)

# =========================
# 7. DataLoaders
# =========================

batch_size = 8

cover_train_loader = DataLoader(cover_train, batch_size=batch_size, shuffle=True)
wm_train_loader    = DataLoader(wm_train, batch_size=batch_size, shuffle=True)

cover_test_loader = DataLoader(cover_test, batch_size=batch_size, shuffle=False)
wm_test_loader    = DataLoader(wm_test, batch_size=batch_size, shuffle=False)

# =========================
# Sample Dataset Visualization
# =========================

def show_samples(dataset, title, n=5):
    plt.figure(figsize=(15,3))
    for i in range(n):
        img = dataset[np.random.randint(0, len(dataset))]

        # MNIST returns (img, label)
        if isinstance(img, tuple):
            img = img[0]

        plt.subplot(1, n, i+1)
        plt.imshow(img.permute(1,2,0))
        plt.title(title)
        plt.axis("off")
    plt.show()


print("Sample Cover Images")
show_samples(cover_ds, "Cover")

print("Sample Watermark Images")
show_samples(wm_ds, "Watermark")

# =========================
# 8. Encoder Network
# =========================

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3,32,3,padding=1),
            nn.ReLU(),
            nn.Conv2d(32,64,3,padding=1),
            nn.ReLU(),
            nn.Conv2d(64,64,3,padding=1),
            nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)

# =========================
# 9. Embedder Network
# =========================

class Embedder(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = Encoder()

        self.decoder = nn.Sequential(
            nn.Conv2d(128,48,3,padding=1),
            nn.ReLU(),
            nn.Conv2d(48,3,3,padding=1),
            nn.Sigmoid()
        )

    def forward(self, cover, watermark):

        fc = self.encoder(cover)
        fw = self.encoder(watermark)

        fw = F.interpolate(fw, fc.shape[-2:], mode="bilinear")

        alpha = 0.15
        beta  = 0.05

        fused = torch.cat([fc, alpha * fw], dim=1)

        out = self.decoder(fused)

        watermarked = cover + beta * (out - cover)

        return torch.clamp(watermarked, 0, 1)

# =========================
# 10. Extractor Network
# =========================

class Extractor(nn.Module):
    def __init__(self, shared_encoder):
        super().__init__()

        self.encoder = shared_encoder

        self.decoder = nn.Sequential(
            nn.Conv2d(64,32,3,padding=1),
            nn.ReLU(),
            nn.Conv2d(32,3,3,padding=1),
            nn.Sigmoid()
        )

    def forward(self, wm_img, cover):

        fw = self.encoder(wm_img)
        fc = self.encoder(cover)

        return self.decoder(fw - fc)

# =========================
# 11. Model Initialization
# =========================

embedder = Embedder().to(device)
extractor = Extractor(embedder.encoder).to(device)

# =========================
# 12. Loss and Optimizer
# =========================

lambda_i   = 1.0
lambda_w   = 0.03
lambda_reg = 0.2

image_loss     = nn.MSELoss()
watermark_loss = nn.L1Loss()

optimizer = torch.optim.Adam(
    list(embedder.parameters()) + list(extractor.parameters()),
    lr=1e-4
)

# =========================
# 13. Training Loop
# =========================

epochs = 30

for epoch in range(epochs):

    embedder.train()
    extractor.train()

    total_loss = 0

    for cover, (wm, _) in tqdm(zip(cover_train_loader, wm_train_loader)):

        cover = cover.to(device)
        wm = wm.to(device)

        wm_img = embedder(cover, wm)
        pred   = extractor(wm_img, cover)

        wm_up = F.interpolate(wm, pred.shape[-2:], mode="bilinear")

        Li = image_loss(wm_img, cover)
        Lw = watermark_loss(pred, wm_up)
        Lreg = torch.mean((wm_img - cover)**2)

        loss = lambda_i*Li + lambda_w*Lw + lambda_reg*Lreg

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch [{epoch+1}/{epochs}] Loss: {total_loss:.4f}")

# =========================
# 14. Evaluation Metrics
# =========================

def normalized_correlation(a, b):
    a = a.flatten()
    b = b.flatten()
    return torch.sum(a*b) / torch.sqrt(torch.sum(a*a)*torch.sum(b*b))


embedder.eval()
extractor.eval()

psnr_list = []
ssim_list = []
nc_list   = []

with torch.no_grad():

    for cover, (wm, _) in zip(cover_test_loader, wm_test_loader):

        cover = cover.to(device)
        wm = wm.to(device)

        wm_img = embedder(cover, wm)
        rec    = extractor(wm_img, cover)

        mse = torch.mean((cover - wm_img)**2)
        psnr = 10 * torch.log10(1 / mse)
        psnr_list.append(psnr.item())

        cover_np = cover[0].cpu().permute(1,2,0).numpy()
        wm_np    = wm_img[0].cpu().permute(1,2,0).numpy()

        ssim_val = ssim(cover_np, wm_np, data_range=1.0, channel_axis=2)
        ssim_list.append(ssim_val)

        wm_up = F.interpolate(wm, rec.shape[-2:], mode="bilinear")
        nc = normalized_correlation(wm_up[0].cpu(), rec[0].cpu())
        nc_list.append(nc.item())

print("\n===== TEST RESULTS =====")
print("Average PSNR:", np.mean(psnr_list))
print("Average SSIM:", np.mean(ssim_list))
print("Average NCC:",   np.mean(nc_list))

# =========================
# 15. Random Visualization
# =========================

idx = np.random.randint(0, len(cover_test))

c = cover_test[idx].unsqueeze(0).to(device)
w = wm_test[idx][0].unsqueeze(0).to(device)

with torch.no_grad():
    wm_img = embedder(c, w)
    rec    = extractor(wm_img, c)

plt.figure(figsize=(12,3))

plt.subplot(1,4,1)
plt.title("Cover")
plt.imshow(c[0].cpu().permute(1,2,0))
plt.axis("off")

plt.subplot(1,4,2)
plt.title("Watermark")
plt.imshow(w[0].cpu().permute(1,2,0))
plt.axis("off")

plt.subplot(1,4,3)
plt.title("Watermarked")
plt.imshow(wm_img[0].cpu().permute(1,2,0))
plt.axis("off")

plt.subplot(1,4,4)
plt.title("Extracted")
plt.imshow(rec[0].cpu().permute(1,2,0))
plt.axis("off")

plt.tight_layout()
plt.show()

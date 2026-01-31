"""
Segmentation Validation Script
Evaluates a trained segmentation head on test data and saves predictions
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from PIL import Image
import cv2
import os
import argparse
from tqdm import tqdm

plt.switch_backend('Agg')

# ---------------- CLASS MAPPING ----------------
value_map = {
    0: 0, 100: 1, 200: 2, 300: 3, 500: 4, 550: 5,
    700: 6, 800: 7, 7100: 8, 10000: 9
}

class_names = [
    'Background', 'Trees', 'Lush Bushes', 'Dry Grass', 'Dry Bushes',
    'Ground Clutter', 'Logs', 'Rocks', 'Landscape', 'Sky'
]

n_classes = len(value_map)

color_palette = np.array([
    [0, 0, 0], [34, 139, 34], [0, 255, 0], [210, 180, 140],
    [139, 90, 43], [128, 128, 0], [139, 69, 19],
    [128, 128, 128], [160, 82, 45], [135, 206, 235]
], dtype=np.uint8)

# ---------------- UTILS ----------------
def convert_mask(mask):
    arr = np.array(mask)
    new_arr = np.zeros_like(arr, dtype=np.uint8)
    for k, v in value_map.items():
        new_arr[arr == k] = v
    return Image.fromarray(new_arr)

def mask_to_color(mask):
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for i in range(n_classes):
        out[mask == i] = color_palette[i]
    return out

# ---------------- DATASET ----------------
class MaskDataset(Dataset):
    def __init__(self, data_dir, transform=None, mask_transform=None):
        self.image_dir = os.path.join(data_dir, "Color_Images")
        self.masks_dir = os.path.join(data_dir, "Segmentation")
        self.transform = transform
        self.mask_transform = mask_transform
        self.data_ids = os.listdir(self.image_dir)

    def __len__(self):
        return len(self.data_ids)

    def __getitem__(self, idx):
        img_name = self.data_ids[idx]
        img = Image.open(os.path.join(self.image_dir, img_name)).convert("RGB")
        mask = Image.open(os.path.join(self.masks_dir, img_name))
        mask = convert_mask(mask)

        if self.transform:
            img = self.transform(img)
            mask = self.mask_transform(mask) * 255

        return img, mask, img_name

# ---------------- MODEL ----------------
class SegmentationHeadConvNeXt(nn.Module):
    def __init__(self, in_channels, out_channels, tokenW, tokenH):
        super().__init__()
        self.H, self.W = tokenH, tokenW
        self.stem = nn.Sequential(nn.Conv2d(in_channels, 128, 7, padding=3), nn.GELU())
        self.block = nn.Sequential(
            nn.Conv2d(128, 128, 7, padding=3, groups=128),
            nn.GELU(),
            nn.Conv2d(128, 128, 1),
            nn.GELU(),
        )
        self.classifier = nn.Conv2d(128, out_channels, 1)

    def forward(self, x):
        B, N, C = x.shape
        x = x.reshape(B, self.H, self.W, C).permute(0, 3, 1, 2)
        return self.classifier(self.block(self.stem(x)))

# ---------------- METRICS ----------------
def compute_iou(pred, target):
    pred = torch.argmax(pred, dim=1)
    pred, target = pred.view(-1), target.view(-1)
    ious = []
    for c in range(n_classes):
        inter = ((pred == c) & (target == c)).sum().float()
        union = ((pred == c) | (target == c)).sum().float()
        ious.append((inter / union).item() if union != 0 else np.nan)
    return np.nanmean(ious), ious

# ---------------- MAIN ----------------
def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default=os.path.join(script_dir, 'segmentation_head.pth'))
    parser.add_argument('--data_dir', type=str, default=os.path.join(script_dir, 'testImages'))
    parser.add_argument('--output_dir', type=str, default='./predictions')
    parser.add_argument('--batch_size', type=int, default=2)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using device:", device)

    w = int(((960 / 2) // 14) * 14)
    h = int(((540 / 2) // 14) * 14)

    transform = transforms.Compose([
        transforms.Resize((h, w)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    mask_transform = transforms.Compose([
        transforms.Resize((h, w)),
        transforms.ToTensor()
    ])

    dataset = MaskDataset(args.data_dir, transform, mask_transform)
    loader = DataLoader(dataset, batch_size=args.batch_size)

    print(f"Loaded {len(dataset)} test images")

    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device).eval()

    sample, _, _ = dataset[0]
    with torch.no_grad():
        emb = backbone.forward_features(sample.unsqueeze(0).to(device))["x_norm_patchtokens"]
    n_embed = emb.shape[2]

    model = SegmentationHeadConvNeXt(n_embed, n_classes, w//14, h//14).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()

    print("Model loaded. Running inference...")

    for imgs, masks, names in tqdm(loader):
        imgs = imgs.to(device)
        with torch.no_grad():
            feats = backbone.forward_features(imgs)["x_norm_patchtokens"]
            preds = model(feats)
            preds = F.interpolate(preds, size=imgs.shape[2:], mode="bilinear")
            preds = torch.argmax(preds, dim=1).cpu().numpy()

        for i, name in enumerate(names):
            color = mask_to_color(preds[i])
            cv2.imwrite(os.path.join(args.output_dir, name), cv2.cvtColor(color, cv2.COLOR_RGB2BGR))

    print("🎉 TEST PREDICTIONS SAVED!")

if __name__ == "__main__":
    main()

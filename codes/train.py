# Initial dataset loader, baseline CNNs, and basic PyTorch training loop.
import argparse, json, random
from collections import OrderedDict
from pathlib import Path

import cv2, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR, SPLITS_DIR, RUNS_DIR = ROOT / "data" / "raw" / "InfraredSolarModules", ROOT / "data" / "splits", ROOT / "runs"
CLASS_NAMES = ["No-Anomaly", "Cell", "Cell-Multi", "Cracking", "Diode", "Diode-Multi",
               "Offline-Module", "Hot-Spot", "Hot-Spot-Multi", "Shadowing", "Soiling", "Vegetation"]
BINARY_NAMES, GRAY_MEAN, GRAY_STD, GAMMA = ["No-Anomaly", "Anomaly"], 0.449, 0.226, 2.0

def load_split(name):
    return pd.read_csv(SPLITS_DIR / f"{name}.csv")

def read_image(path, size="96x160", preprocess="none"):
    w, h = [int(v) for v in size.lower().split("x")]
    img = cv2.resize(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), (w, h), interpolation=cv2.INTER_LINEAR)
    if preprocess == "gamma":
        return (img.astype(np.float32) / 255.0) ** GAMMA
    return img.astype(np.float32) / 255.0

class ThermalDataset(Dataset):
    def __init__(self, df, task, size="96x160", preprocess="none"):
        self.labels = df["binary_label" if task == "binary" else "label_id"].to_numpy()
        self.images = torch.from_numpy(np.stack([read_image(RAW_DIR / f, size, preprocess) for f in df["file"]])).unsqueeze(1)

    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        return (self.images[i] - GRAY_MEAN) / GRAY_STD, int(self.labels[i])

def small_cnn(num_classes):
    layers, prev = [], 1
    for w in (32, 64, 128, 256):
        layers += [nn.Conv2d(prev, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        prev = w
    return nn.Sequential(OrderedDict(features=nn.Sequential(*layers), pool=nn.AdaptiveAvgPool2d(1), classifier=nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(prev, num_classes))))

def hwang_cnn(num_classes, height, width):
    layers, prev = [], 1
    for f in (32, 64, 128, 256, 512, 1024):
        layers += [nn.Conv2d(prev, f, 2, padding="same"), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        prev = f
    features = nn.Sequential(*layers)
    with torch.no_grad(): n_flat = features(torch.zeros(1, 1, height, width)).numel()
    return nn.Sequential(OrderedDict(features=features, classifier=nn.Sequential(nn.Flatten(), nn.Linear(n_flat, 256), nn.ReLU(inplace=True), nn.Linear(256, num_classes))))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="small_cnn"); p.add_argument("--task", default="binary")
    p.add_argument("--epochs", type=int, default=15); p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_cls = 2 if args.task == "binary" else len(CLASS_NAMES)
    model = (hwang_cnn(n_cls, 160, 96) if args.model == "hwang_cnn" else small_cnn(n_cls)).to(device)
    print(f"Initialized {args.model} ({sum(x.numel() for x in model.parameters())} params) on {device}")

if __name__ == "__main__":
    main()

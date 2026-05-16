import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, random_split
import torchvision.transforms.functional as TF
import torch


class StanfordBackgroundDataset(Dataset):
    def __init__(self, img_dir, label_dir, indices, img_size=256):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.img_size = img_size
        all_names = sorted([
            f[:-4] for f in os.listdir(img_dir) if f.endswith(".jpg")
        ])
        self.names = [all_names[i] for i in indices]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        img = Image.open(os.path.join(self.img_dir, name + ".jpg")).convert("RGB")
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        img = TF.to_tensor(img)
        img = TF.normalize(img, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

        label_path = os.path.join(self.label_dir, name + ".regions.txt")
        label = np.loadtxt(label_path, dtype=np.int64)
        h, w = label.shape
        row_idx = (np.arange(self.img_size) * h // self.img_size)
        col_idx = (np.arange(self.img_size) * w // self.img_size)
        label = label[np.ix_(row_idx, col_idx)]
        label = np.clip(label, 0, 7)
        label = torch.from_numpy(label)

        return img, label


def get_datasets(data_dir, img_size, train_ratio, seed):
    img_dir = os.path.join(data_dir, "images")
    label_dir = os.path.join(data_dir, "labels")
    all_names = sorted([f[:-4] for f in os.listdir(img_dir) if f.endswith(".jpg")])
    n = len(all_names)
    n_train = int(n * train_ratio)

    rng = torch.Generator().manual_seed(seed)
    indices = torch.randperm(n, generator=rng).tolist()
    train_idx, val_idx = indices[:n_train], indices[n_train:]

    train_ds = StanfordBackgroundDataset(img_dir, label_dir, train_idx, img_size)
    val_ds = StanfordBackgroundDataset(img_dir, label_dir, val_idx, img_size)
    return train_ds, val_ds

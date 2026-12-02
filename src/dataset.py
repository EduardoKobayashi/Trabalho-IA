from pathlib import Path
import json
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

DATASET_PATH = Path("chinese-character-dataset")
BATCH_SIZE = 64 # Trocar para 32 se estourar a memória
NUM_WORKERS = 4
SEED = 42

class CharacterDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, transform=None):
        self.x = x
        self.y = y
        self.transform = transform


    def __len__(self):
        return len(self.y)

    def __getitem__(self, index) -> Any:
        img = torch.from_numpy(np.array(self.x[index], copy= True))
        label = torch.tensor(int(self.y[index]), dtype=torch.long)

        if self.transform is not None:
            img = self.transform(img)

        return img, label

def get_transforms():
    train_tf = v2.Compose([
        v2.RandomRotation(degrees=(-8,8)),
    ])
    eval_tf = None

    return train_tf, eval_tf


def build_dataloaders(  
    dataset_path: Path = DATASET_PATH,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
):
    X_train = np.load(dataset_path / "X_train.npy", mmap_mode="r")
    y_train = np.load(dataset_path / "y_train.npy", mmap_mode="r")
    X_val   = np.load(dataset_path / "X_validation.npy", mmap_mode="r")
    y_val   = np.load(dataset_path / "y_validation.npy", mmap_mode="r")
    X_test  = np.load(dataset_path / "X_test.npy", mmap_mode="r")
    y_test  = np.load(dataset_path / "y_test.npy", mmap_mode="r")

    with open(dataset_path / "classes.json", "r", encoding="utf-8") as f:
        classes = json.load(f)

    train_tf, eval_tf = get_transforms()

    train_ds = CharacterDataset(X_train, y_train, transform=train_tf)
    val_ds   = CharacterDataset(X_val,   y_val,   transform=eval_tf)
    test_ds  = CharacterDataset(X_test,  y_test,  transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    return {
        "train": train_loader,
        "val":   val_loader,
        "test":  test_loader,
        "classes": classes,             # lista de 100 caracteres em ordem de índice
        "num_classes": len(classes),
        "sizes": (len(train_ds), len(val_ds), len(test_ds)),
    }

if __name__ == "__main__":
    loaders = build_dataloaders()
    print("Nº de classes:", loaders["num_classes"])
    print("Tamanhos (train/val/test):", loaders["sizes"])

    xb, yb = next(iter(loaders["train"]))
    print("Shape do batch:", xb.shape, yb.shape, xb.dtype)
    print("Faixa dos pixels:", float(xb.min()), float(xb.max()))
    print("Primeira classe:", loaders["classes"][0])
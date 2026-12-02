from pathlib import Path
from typing import Any


import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from sklearn.model_selection import train_test_split

DATA_ROOT = Path("data/raw")
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 4
SEED = 32

TRAIN_RATIO = 0.7
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15


def get_transforms():
    train_tf = transforms.Compose ([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.Grayscale(num_output_channels=1),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor,
        transforms.Normalize(mean=[0.5],std=[0.5])
    ])

    eval_tf = transforms.Compose({
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor,
        transforms.Normalize(mean=[0.5],std=[0.5])
    })

    return train_tf, eval_tf

class SubsetWithTransform(Dataset):
    def __init__(self, subset: Subset, transform = None ):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        img, label = self.subset[index] # type: ignore
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def stratified_split(targets, seed=SEED):
    idx = list(range(len(targets)))

    train_idx, temp_idx = train_test_split(
        idx,
        test_size=(VALIDATION_RATIO+TEST_RATIO),
        stratify=targets,
        random_state=SEED
    )

    temp_targets = [targets[i] for i in temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=TEST_RATIO/(VALIDATION_RATIO+TEST_RATIO),
        stratify=temp_targets,
        random_state=seed

    )
    return train_idx, val_idx, test_idx

def build_dataloaders(
    data_root: Path = DATA_ROOT,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    seed: int = SEED
):
    train_tf, eval_tf = get_transforms()
    base = ImageFolder(root=data_root, transform=None)
    targets = [t for _, t in base.samples]

    train_idx, val_idx, test_idx = stratified_split(targets, seed)

    train_ds = SubsetWithTransform(Subset(base, train_idx), transform=train_tf)
    val_ds = SubsetWithTransform(Subset(base, val_idx), transform=eval_tf)
    test_ds = SubsetWithTransform(Subset(base, test_idx), transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)

    return {"train":train_loader,
            "val": val_loader, 
            "test":test_loader, 
            "classes":base.classes, 
            "num_classes":len(base.classes), 
            "sizes":(len(train_ds),len(val_ds), len(test_ds))}

if __name__=="__main__":
    loaders = build_dataloaders()

    print("N° de classes:", loaders["num_classes"])
    print("Tamanhos (train/val/test):", loaders["sizes"])

    xb, yb = next(iter(loaders["train"]))
    print("Shape do batch: ", xb.shape,yb.shape,xb.dtype)
    print("Faixa dos pixels: ", float(xb.min()), float(yb.min()))
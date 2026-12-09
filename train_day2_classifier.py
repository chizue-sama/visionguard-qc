from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLASSES = ["ok", "scratch", "dent", "stain"]


def ensure_crop_dataset(root: Path) -> None:
    train_dir = root / "train"
    if train_dir.exists() and any(train_dir.iterdir()):
        return

    print("No dataset found in data/crops/train. Generating synthetic surface crops...")
    rng = np.random.default_rng(42)
    splits = {"train": 160, "val": 40}

    for split, count in splits.items():
        for cls_name in CLASSES:
            out_dir = root / split / cls_name
            out_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(count):
                base_val = int(rng.integers(105, 185))
                slope = int(rng.integers(-25, 25))
                grad = np.clip(np.linspace(base_val - slope, base_val + slope, 128), 40, 230).astype(np.uint8)
                img = np.tile(grad, (128, 1))
                bgr = cv2.merge([img, img, img])

                noise = rng.normal(0, 7, bgr.shape).astype(np.int16)
                bgr = np.clip(bgr.astype(np.int16) + noise, 0, 255).astype(np.uint8)

                if cls_name == "scratch":
                    p1 = (int(rng.integers(15, 45)), int(rng.integers(15, 110)))
                    p2 = (int(rng.integers(80, 115)), int(rng.integers(15, 110)))
                    cv2.line(bgr, p1, p2, (35, 35, 40), thickness=int(rng.integers(2, 4)))
                elif cls_name == "dent":
                    center = (int(rng.integers(38, 90)), int(rng.integers(38, 90)))
                    radius = int(rng.integers(14, 26))
                    cv2.circle(bgr, center, radius, (55, 55, 70), thickness=-1)
                elif cls_name == "stain":
                    tl = (int(rng.integers(20, 60)), int(rng.integers(20, 60)))
                    br = (tl[0] + int(rng.integers(28, 52)), tl[1] + int(rng.integers(28, 52)))
                    color = (int(rng.integers(25, 60)), int(rng.integers(85, 135)), int(rng.integers(145, 205)))
                    cv2.rectangle(bgr, tl, br, color, thickness=-1)

                cv2.imwrite(str(out_dir / f"{cls_name}_{idx:04d}.png"), bgr)


class CropFolderDataset(Dataset):
    def __init__(self, split_dir: Path, classes: list[str], transform: A.Compose) -> None:
        self.samples: list[tuple[Path, int]] = []
        self.classes = classes
        self.transform = transform

        for label_idx, cls_name in enumerate(classes):
            cls_dir = split_dir / cls_name
            if not cls_dir.exists():
                continue
            for img_path in sorted(cls_dir.glob("*")):
                if img_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
                    self.samples.append((img_path, label_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        bgr = cv2.imread(str(path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        augmented = self.transform(image=rgb)
        return augmented["image"], label


def get_transforms(img_size: int = 224) -> tuple[A.Compose, A.Compose]:
    train_tf = A.Compose([
        A.RandomResizedCrop(size=(img_size, img_size), scale=(0.75, 1.0), ratio=(0.85, 1.15)),
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-20, 20), p=0.7),
        A.CLAHE(clip_limit=2.0, p=0.4),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.6),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])
    val_tf = A.Compose([
        A.Resize(height=img_size, width=img_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])
    return train_tf, val_tf


def save_augmentation_preview(dataset: CropFolderDataset, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    mean = np.array(IMAGENET_MEAN)
    std = np.array(IMAGENET_STD)
    indices = np.linspace(0, len(dataset) - 1, 8, dtype=int)

    for ax, idx in zip(axes.flat, indices):
        tensor_img, label = dataset[int(idx)]
        img = tensor_img.permute(1, 2, 0).numpy() * std + mean
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(f"Label: {dataset.classes[label]}")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved augmentation check grid -> {out_path}")


def main() -> None:
    data_root = Path("data/crops")
    ensure_crop_dataset(data_root)

    train_tf, val_tf = get_transforms(img_size=224)
    train_ds = CropFolderDataset(data_root / "train", CLASSES, train_tf)
    val_ds = CropFolderDataset(data_root / "val", CLASSES, val_tf)
    save_augmentation_preview(train_ds, Path("reports/day02_aug_preview.png"))

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone_name = "mobilenetv3_small_100"
    model = timm.create_model(backbone_name, pretrained=True, num_classes=len(CLASSES)).to(device)

    counts = np.bincount([lbl for _, lbl in train_ds.samples], minlength=len(CLASSES))
    weights = (counts.sum() / np.maximum(counts, 1)).astype(np.float32)
    weights = weights / weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))

    for name, param in model.named_parameters():
        param.requires_grad = "classifier" in name or "head" in name or "fc" in name
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)

    best_acc = 0.0
    total_epochs = 8

    for epoch in range(1, total_epochs + 1):
        if epoch == 3:
            for param in model.parameters():
                param.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
            print("Unfroze backbone for full fine-tuning.")

        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)

        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x.to(device))
                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_targets.extend(y.numpy())

        val_acc = float(np.mean(np.array(all_preds) == np.array(all_targets)))
        print(f"Epoch {epoch:02d}/{total_epochs} | Train Loss: {train_loss / len(train_ds):.4f} | Val Acc: {val_acc:.2%}")

        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "backbone": backbone_name,
                    "classes": CLASSES,
                    "img_size": 224,
                    "state_dict": model.state_dict(),
                },
                "models/defect_cls_timm.pt",
            )
            best_preds, best_targets = all_preds, all_targets

    cm = confusion_matrix(best_targets, best_preds, labels=list(range(len(CLASSES))))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title(f"Checkpoint 2 Validation Confusion Matrix (Acc: {best_acc:.1%})")
    plt.tight_layout()
    plt.savefig("reports/day02_confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(f"Saved best model -> models/defect_cls_timm.pt (Best Val Acc: {best_acc:.2%})")


if __name__ == "__main__":
    main()
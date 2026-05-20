from typing import cast

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import swanlab

from model.model import RCNN


def get_dataloaders(batch_size: int = 256):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    train_ds = datasets.MNIST("data", train=True, download=True, transform=transform)
    test_ds = datasets.MNIST("data", train=False, download=True, transform=transform)

    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )
    test_dl = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )

    return train_dl, test_dl


def train_epoch(model, loader, optimizer, scaler, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        optimizer.zero_grad()

        with torch.amp.autocast("cuda"):
            logits, n_eff = model(x)
            ce_loss = F.cross_entropy(logits, y)
            loss = ce_loss * n_eff + 0.01 * n_eff

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        with torch.amp.autocast("cuda"):
            logits, n_eff = model(x)
            ce_loss = F.cross_entropy(logits, y)
            loss = ce_loss * n_eff + 0.01 * n_eff

        total_loss += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)

    return total_loss / total, correct / total


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    train_dl, test_dl = get_dataloaders(batch_size=256)

    model = RCNN(in_channels=1, num_classes=10, n_max=5).to(device)

    compile_backend = "none"
    if device == "cuda":
        for backend in ["inductor", "aot_eager"]:
            try:
                test_model = RCNN(in_channels=1, num_classes=10, n_max=5).to(device)
                compiled = torch.compile(test_model, backend=backend)
                compiled(torch.randn(1, 1, 28, 28, device=device))
                model = cast(RCNN, torch.compile(model, backend=backend))
                compile_backend = backend
                break
            except Exception:
                pass
    print(f"torch.compile backend: {compile_backend}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None

    swanlab.init(
        project="rcnn-mnist",
        experiment_name="rcnn-nmax5",
        config={
            "model": "RCNN",
            "in_channels": 1,
            "num_classes": 10,
            "n_max": 5,
            "batch_size": 256,
            "optimizer": "AdamW",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "scheduler": "CosineAnnealingLR",
            "lambda_cost": 0.01,
            "amp": True,
            "compile": compile_backend,
            "num_workers": 4,
        },
    )

    best_acc = 0.0
    epochs = 100

    for epoch in range(epochs):
        train_loss, train_acc = train_epoch(model, train_dl, optimizer, scaler, device)
        test_loss, test_acc = evaluate(model, test_dl, device)
        scheduler.step()

        n_eff = F.sigmoid(model.log_alpha).item() * model.n_max + 1.0

        swanlab.log({
            "train/loss": train_loss,
            "train/acc": train_acc,
            "test/loss": test_loss,
            "test/acc": test_acc,
            "depth/n_eff": n_eff,
            "depth/log_alpha": model.log_alpha.item(),
            "lr": scheduler.get_last_lr()[0],
        })

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), "best_model.pt")

        print(
            f"Epoch {epoch + 1:3d}/{epochs} | "
            f"train loss: {train_loss:.4f} acc: {train_acc:.4f} | "
            f"test loss: {test_loss:.4f} acc: {test_acc:.4f} | "
            f"n_eff: {n_eff:.2f}"
        )

    print(f"\nBest test accuracy: {best_acc:.4f}")
    swanlab.finish()


if __name__ == "__main__":
    main()

"""
Train the CNN on CIFAR-10 and save everything the web app needs.

    python train.py                 # 15 epochs
    python train.py --epochs 5      # quicker, a bit less accurate

If you already ran the notebook, copy its `data` folder (the one containing
`cifar-10-batches-py`) into this project folder and nothing will be downloaded.
Otherwise CIFAR-10 (~170 MB) is downloaded automatically the first time.

Saves:
    model/cnn_model.pt     trained weights (best epoch)
    model/metrics.json     test accuracy, per-class accuracy
    static/samples/*.png   one test image per class for the website's "try one" gallery
"""
import argparse
import copy
import json
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10

from model_def import CLASSES, CNN, MEAN, STD


def evaluate(model, loader, device):
    model.eval()
    correct = torch.zeros(10)
    total = torch.zeros(10)
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            predicted = model(images).argmax(1)
            for c in range(10):
                mask = labels == c
                total[c] += mask.sum().item()
                correct[c] += (predicted[mask] == c).sum().item()
    return (correct.sum() / total.sum()).item(), (correct / total).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--data", default="data", help="folder that contains cifar-10-batches-py")
    args = parser.parse_args()

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on: {device}")

    # Data augmentation: random shifts and mirror images, so the model
    # can't just memorise the 50,000 training pictures.
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    trainset = CIFAR10(root=args.data, train=True, download=True, transform=train_tf)
    testset = CIFAR10(root=args.data, train=False, download=True, transform=test_tf)
    trainloader = DataLoader(trainset, batch_size=64, shuffle=True, num_workers=2)
    testloader = DataLoader(testset, batch_size=256, num_workers=2)

    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    # learning rate slowly goes down to 0 -> better final accuracy
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc, best_state = 0.0, None
    for epoch in range(args.epochs):
        model.train()
        start, running = time.time(), 0.0
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running += loss.item()
        scheduler.step()

        acc, _ = evaluate(model, testloader, device)
        print(f"epoch {epoch + 1}/{args.epochs}  loss = {running / len(trainloader):.4f}  "
              f"test accuracy = {acc * 100:.2f}%  ({time.time() - start:.0f}s)")
        if acc > best_acc:
            best_acc, best_state = acc, copy.deepcopy(model.state_dict())

    # ---------- save ----------
    model.load_state_dict(best_state)
    acc, per_class = evaluate(model, testloader, device)

    os.makedirs("model", exist_ok=True)
    torch.save(model.state_dict(), os.path.join("model", "cnn_model.pt"))
    with open(os.path.join("model", "metrics.json"), "w") as f:
        json.dump({
            "test_accuracy": round(acc * 100, 2),
            "per_class_accuracy": {c: round(a * 100, 1) for c, a in zip(CLASSES, per_class)},
            "train_size": len(trainset),
            "test_size": len(testset),
            "epochs": args.epochs,
        }, f, indent=2)

    # one test image of each class for the website's sample gallery
    os.makedirs(os.path.join("static", "samples"), exist_ok=True)
    saved = set()
    for img, label in zip(testset.data, testset.targets):
        if label not in saved:
            Image.fromarray(img).save(os.path.join("static", "samples", f"{CLASSES[label]}.png"))
            saved.add(label)
        if len(saved) == 10:
            break

    print(f"\nBest test accuracy: {acc * 100:.2f}%")
    for c, a in zip(CLASSES, per_class):
        print(f"  {c:<11} {a * 100:.1f}%")
    print("Saved model/cnn_model.pt — now run:  python app.py")


if __name__ == "__main__":   # required on Windows when num_workers > 0
    main()

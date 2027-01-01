#!/usr/bin/env python3
"""Train the differentiable PyTorch PCNN digital twin on your own image folder.

Expected folder layout (up to 10 classes for the default 10-output FC2 head):
    my_dataset/
        class_0/
            img001.png
            ...
        class_1/
            ...

Requires PyTorch:
    pip install "photonic-cnn[torch]"

Usage:
    python examples/train_custom_images.py --data-dir ./my_dataset --epochs 20
"""

from __future__ import annotations

import argparse
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PCNN digital twin on a custom image folder.")
    parser.add_argument("--data-dir", type=str, required=True, help="Root folder containing <class_name>/*.png subfolders.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument("--invert", action="store_true", help="Invert image pixel intensities.")
    parser.add_argument("--noise-augment", action="store_true", help="Inject MZI phase noise during training.")
    parser.add_argument("--output", type=str, default="custom_pcnn_phases.npz", help="Output .npz phase checkpoint.")
    args = parser.parse_args()

    import torch
    import torch.nn as nn
    from photonic_cnn.digital_twin import (
        PhaseNoiseAugmentation,
        PhotonicPCNNPyTorch,
        load_image_folder_torch,
    )

    train_loader, test_loader, class_names = load_image_folder_torch(
        args.data_dir, batch_size=args.batch_size, invert=args.invert
    )
    print(f"Loaded classes ({len(class_names)}): {class_names}")
    if len(class_names) > 10:
        raise ValueError("Default PCNN FC2 head supports up to 10 classes.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PhotonicPCNNPyTorch(n_classes=10).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    augmenter = PhaseNoiseAugmentation(sigma_theta=0.02, sigma_phi=0.05) if args.noise_augment else None

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            if augmenter is not None:
                with augmenter.inject(model):
                    logits = model(images)
            else:
                logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item())

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                preds = torch.argmax(model(images), dim=1)
                correct += int((preds == labels).sum().item())
                total += int(labels.size(0))

        acc = (correct / total * 100.0) if total else 0.0
        print(f"Epoch {epoch:2d}/{args.epochs} | loss={total_loss / max(1, len(train_loader)):.4f} | val_acc={acc:.2f}%")

    params = {name: param.detach().cpu().numpy() for name, param in model.named_parameters()}
    np.savez(args.output, **params)
    print(f"Saved trained phases -> {args.output}")


if __name__ == "__main__":
    main()


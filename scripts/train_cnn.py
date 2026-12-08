"""
Train the CNN pathology detector on clean speech (no noise augmentation yet).
This gives you a first baseline number tonight.

Usage:
    python train_cnn.py --manifest data/manifest.csv --splits data/splits.csv \
        --epochs 30 --batch_size 32 --out checkpoints/cnn_clean.pt
"""
import argparse
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).parent.parent / "data"))
sys.path.append(str(Path(__file__).parent / "data"))
sys.path.append(str(Path(__file__).parent / "models"))
from cnn_dataset import CNNSegmentDataset
from cnn_model import CNNPathologyDetector


def speaker_level_eval(model, loader, device):
    """Soft-vote segment predictions per speaker, return accuracy + balanced accuracy."""
    model.eval()
    speaker_probs = defaultdict(list)  # speaker_id -> list of softmax probs (for class 1)
    speaker_label = {}

    with torch.no_grad():
        for feats, labels, speaker_ids in loader:
            feats = feats.to(device)
            logits = model(feats)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            for p, lbl, spk in zip(probs, labels.numpy(), speaker_ids):
                speaker_probs[spk].append(p)
                speaker_label[spk] = lbl

    correct = 0
    total = 0
    class_correct = defaultdict(int)
    class_total = defaultdict(int)
    for spk, probs in speaker_probs.items():
        mean_prob = np.mean(probs)
        pred = 1 if mean_prob >= 0.5 else 0
        true = speaker_label[spk]
        correct += int(pred == true)
        total += 1
        class_total[true] += 1
        class_correct[true] += int(pred == true)

    accuracy = correct / total if total > 0 else 0.0
    per_class_acc = {c: class_correct[c] / class_total[c] for c in class_total}
    balanced_acc = np.mean(list(per_class_acc.values())) if per_class_acc else 0.0
    return accuracy, balanced_acc, per_class_acc, total


def collate_fn(batch):
    feats, labels, speaker_ids = zip(*batch)
    feats = torch.stack(feats)
    labels = torch.tensor(labels, dtype=torch.long)
    return feats, labels, list(speaker_ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default="data/manifest.csv")
    parser.add_argument("--splits", type=str, default="data/splits.csv")
    parser.add_argument("--out", type=str, default="checkpoints/cnn_clean.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--factor", type=float, default=0.5)
    parser.add_argument("--min_lr_ratio", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading datasets (this indexes+loads every audio file once, may take a bit)...")
    train_ds = CNNSegmentDataset(args.manifest, args.splits, "train")
    val_ds = CNNSegmentDataset(args.manifest, args.splits, "val", cache_audio=True)

    # class weights from training segment distribution (imbalance handling)
    labels_train = [int(train_ds.entries[i]['label']) for i, _, _ in train_ds.index]
    n0 = labels_train.count(0)
    n1 = labels_train.count(1)
    print(f"Train segments: class0={n0}, class1={n1}")
    weight = torch.tensor([1.0 / max(n0, 1), 1.0 / max(n1, 1)], dtype=torch.float32)
    weight = weight / weight.sum() * 2  # normalize roughly
    weight = weight.to(device)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, collate_fn=collate_fn)

    # infer input shape from one sample
    sample_feat, _, _ = train_ds[0]
    input_shape = tuple(sample_feat.shape)
    print(f"Input feature shape: {input_shape}")

    model = CNNPathologyDetector(input_shape=input_shape).to(device)
    print(f"Model flattened dim: {model.flat_dim}")

    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=args.patience, factor=args.factor)

    initial_lr = args.lr
    min_lr = initial_lr * args.min_lr_ratio

    best_val_bal_acc = -1.0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for feats, labels, _ in train_loader:
            feats, labels = feats.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(feats)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        val_acc, val_bal_acc, per_class, n_spk = speaker_level_eval(model, val_loader, device)
        scheduler.step(val_bal_acc)
        current_lr = optimizer.param_groups[0]['lr']

        print(f"Epoch {epoch+1}/{args.epochs} | train_loss={avg_loss:.4f} | "
              f"val_acc={val_acc:.4f} | val_balanced_acc={val_bal_acc:.4f} | "
              f"per_class={per_class} | n_speakers={n_spk} | lr={current_lr:.6f}")

        if val_bal_acc > best_val_bal_acc:
            best_val_bal_acc = val_bal_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'input_shape': input_shape,
                'epoch': epoch,
                'val_balanced_acc': val_bal_acc,
            }, args.out)
            print(f"  -> saved best checkpoint (val_balanced_acc={val_bal_acc:.4f})")

        if current_lr < min_lr:
            print(f"LR {current_lr:.6f} below threshold {min_lr:.6f}, stopping.")
            break

    print(f"\nTraining done. Best val balanced accuracy: {best_val_bal_acc:.4f}")
    print(f"Checkpoint saved at: {args.out}")


if __name__ == "__main__":
    main()
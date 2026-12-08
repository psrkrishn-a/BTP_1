"""
Train the CNN with options the first train_cnn.py lacked:
  --group phrase|all   train/val only on sentence ("phrase") recordings, or on everything
  --noise_aug          noise augmentation (QUT-NOISE session --noise_session, SNR {5,10,15,20},
                       street/home/car); each training utterance is noisy with prob --noise_prob
                       every epoch, val set is augmented once with fixed noise (paper Sec. IV-D)

Same recipe as the paper / train_cnn.py: SGD lr 1e-3 (no momentum), wd 5e-4, class-weighted CE,
ReduceLROnPlateau(max val balanced acc, patience 5, factor 0.5), stop when lr < 1e-4 * lr0 or 100 epochs.
Checkpoint format is identical to train_cnn.py, so adapt_cnn.py loads it unchanged.

  python scripts/train_cnn_v2.py --group phrase --out checkpoints/cnn_phrase_clean.pt
  python scripts/train_cnn_v2.py --group phrase --noise_aug --out checkpoints/cnn_phrase_noisy.pt
"""
import argparse
import csv
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).parent))
from adapt_cnn import collect, make_feats, seg_probs
from cnn_dataset import CNNSegmentDataset
from cnn_model import CNNPathologyDetector
from noise_mixing import QUTNoiseBank, get_noise_segment

SNRS, CATS = [5, 10, 15, 20], ["street", "home", "car"]


def phrase_manifest(src, dst):
    rows = list(csv.DictReader(open(src, newline="", encoding="utf-8")))
    keep = [r for r in rows if r["task"] == "phrase"]
    tmp = f"{dst}.{os.getpid()}.tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(keep)
    os.replace(tmp, dst)   # atomic: concurrent readers never see a partial file
    print(f"{dst}: {len(keep)} phrase rows (of {len(rows)})")
    return dst


def noisy_audio(u, bank, rng, dev):
    cat, snr = rng.choice(CATS), rng.choice(SNRS)
    seg = get_noise_segment(bank.get_audio(cat, rng), len(u["np"]), rng)
    n = torch.from_numpy(np.asarray(seg, np.float32)).to(dev)
    x = u["audio"]
    pn = n.pow(2).mean()
    if pn < 1e-12:
        return x
    return x + 10 ** (-snr / 20) * torch.sqrt(x.pow(2).mean() / pn) * n


def speaker_eval(model, utts, feats):
    model.eval()
    agg = {}
    for u, f in zip(utts, feats):
        s, n = seg_probs(model, f)
        a = agg.setdefault(u["spk"], [0.0, 0, u["label"]])
        a[0] += s
        a[1] += n
    pred = {k: int(v[0] / v[1] >= 0.5) for k, v in agg.items()}
    y = {k: v[2] for k, v in agg.items()}
    rec = {c: np.mean([pred[k] == c for k in y if y[k] == c]) for c in (0, 1) if c in y.values()}
    acc = np.mean([pred[k] == y[k] for k in y])
    return acc, float(np.mean(list(rec.values()))), rec.get(0, np.nan), rec.get(1, np.nan), len(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--group", choices=["phrase", "all"], default="phrase")
    ap.add_argument("--noise_aug", action="store_true")
    ap.add_argument("--noise_prob", type=float, default=0.5)
    ap.add_argument("--noise_dir", default="data/QUT-NOISE")
    ap.add_argument("--noise_session", default="1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=5e-4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--factor", type=float, default=0.5)
    ap.add_argument("--min_lr_ratio", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = torch.device(a.device)
    win = torch.hann_window(160, periodic=False, device=dev)

    manifest = a.manifest
    if a.group == "phrase":
        manifest = phrase_manifest(a.manifest, "data/manifest_phrase.csv")
    ds = {s: CNNSegmentDataset(manifest, a.splits, s, cache_audio=True) for s in ("train", "val", "test")}
    train, val, test = (collect(ds[s], dev) for s in ("train", "val", "test"))
    for u in train + val + test:
        u["feats"] = make_feats(u["audio"], u["starts"], win)
    print(f"train {len(train)} utts / val {len(val)} / test {len(test)}")

    bank = None
    if a.noise_aug:
        bank = QUTNoiseBank(a.noise_dir)
        bank.category_files = {c: [p for p in v if p.stem.endswith("-" + a.noise_session)]
                               for c, v in bank.category_files.items()}
        vrng = random.Random(1234)                       # fixed augmentation of the val set
        val_feats = [make_feats(noisy_audio(u, bank, vrng, dev), u["starts"], win) for u in val]
    else:
        val_feats = [u["feats"] for u in val]

    y_all = torch.cat([torch.full((len(u["starts"]),), u["label"], dtype=torch.long) for u in train])
    n1 = int(y_all.sum()); n0 = len(y_all) - n1
    w = torch.tensor([1.0 / max(n0, 1), 1.0 / max(n1, 1)])
    weight = (w / w.sum() * 2).to(dev)
    y_all = y_all.to(dev)
    print(f"train segments: class0={n0} class1={n1} weight={weight.tolist()}")

    model = CNNPathologyDetector(input_shape=(1, 81, 50)).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=a.patience, factor=a.factor)
    best, min_lr = -1.0, a.lr * a.min_lr_ratio
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for ep in range(a.epochs):
        with torch.no_grad():
            parts = []
            for u in train:
                if bank is not None and rng.random() < a.noise_prob:
                    parts.append(make_feats(noisy_audio(u, bank, rng, dev), u["starts"], win))
                else:
                    parts.append(u["feats"])
            X = torch.cat(parts)
        model.train()
        perm = torch.randperm(X.shape[0], device=dev)
        tot, nb = 0.0, 0
        for k in range(0, X.shape[0], a.batch_size):
            b = perm[k:k + a.batch_size]
            opt.zero_grad()
            loss = F.cross_entropy(model(X[b]), y_all[b], weight=weight)
            loss.backward()
            opt.step()
            tot += loss.item(); nb += 1
        acc, bal, r0, r1, nspk = speaker_eval(model, val, val_feats)
        sched.step(bal)
        lr = opt.param_groups[0]["lr"]
        print(f"ep {ep + 1:3d} | loss {tot / nb:.4f} | val acc {acc:.3f} bal {bal:.3f} "
              f"(healthy {r0:.2f} path {r1:.2f}, {nspk} spk) | lr {lr:.2e} | {time.time() - t0:.0f}s")
        if bal > best:
            best = bal
            torch.save({"model_state_dict": model.state_dict(), "input_shape": (1, 81, 50),
                        "epoch": ep, "val_balanced_acc": bal, "args": vars(a)}, a.out)
            print("  -> saved best")
        if lr < min_lr:
            print("lr below threshold, stopping")
            break

    ck = torch.load(a.out, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    acc, bal, r0, r1, nspk = speaker_eval(model, test, [u["feats"] for u in test])
    print(f"\nBEST epoch {ck['epoch'] + 1} (val bal {ck['val_balanced_acc']:.3f})")
    print(f"CLEAN TEST ({a.group}): acc {acc:.3f} bal {bal:.3f} | healthy recall {r0:.2f} "
          f"path recall {r1:.2f} | {nspk} speakers")
    print(f"saved: {a.out}")


if __name__ == "__main__":
    main()

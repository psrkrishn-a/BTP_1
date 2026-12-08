"""
Build a manifest of all .nsp files with metadata, then create a speaker-level
train/val/test split (no speaker appears in more than one split).

Usage:
    python build_manifest.py \
        --healthy data/raw/healthy --dysphonia data/raw/dysphonie \
        --out_manifest data/manifest.csv --out_splits data/splits.csv
"""
import argparse
import csv
from pathlib import Path
import random


def load_overview(csv_path):
    """Returns dict: AufnahmeID (str) -> row dict"""
    rows = {}
    with open(csv_path, newline='', encoding='utf-8', errors='replace') as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows[r['AufnahmeID']] = r
    return rows


def scan_dataset(root, label, overview):
    """root: healthy or dysphonia dir. label: 0 or 1. Returns list of dict rows."""
    root = Path(root)
    entries = []
    missing_meta = 0
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        aufnahme_id = folder.name
        meta = overview.get(aufnahme_id)
        if meta is None:
            missing_meta += 1
            continue
        nsp_files = list(folder.rglob("*.nsp"))
        for f in nsp_files:
            entries.append({
                "filepath": str(f),
                "aufnahme_id": aufnahme_id,
                "sprecher_id": meta["SprecherID"],
                "gender": meta["Geschlecht"],
                "diagnose": meta.get("Diagnose", ""),
                "pathologien": meta.get("Pathologien", ""),
                "task": f.stem.split("-", 1)[-1] if "-" in f.stem else f.stem,
                "label": label,
            })
    if missing_meta:
        print(f"  WARNING: {missing_meta} folders in {root} had no matching overview.csv row")
    return entries


def speaker_level_split(entries, train_ratio=0.8, val_ratio=0.1, seed=42):
    """Split by sprecher_id (speaker), stratified by label, so no speaker leaks across splits."""
    rnd = random.Random(seed)

    # group speakers by label
    speakers_by_label = {}
    for e in entries:
        key = (e["sprecher_id"], e["label"])
        speakers_by_label.setdefault(e["label"], set()).add(e["sprecher_id"])

    split_map = {}  # sprecher_id -> split name
    for label, speakers in speakers_by_label.items():
        speakers = sorted(speakers)  # deterministic order before shuffle
        rnd.shuffle(speakers)
        n = len(speakers)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        for i, sp in enumerate(speakers):
            if i < n_train:
                split_map[sp] = "train"
            elif i < n_train + n_val:
                split_map[sp] = "val"
            else:
                split_map[sp] = "test"

    return split_map


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--healthy", type=str, default="data/raw/healthy")
    parser.add_argument("--dysphonia", type=str, default="data/raw/dysphonie")
    parser.add_argument("--out_manifest", type=str, default="data/manifest.csv")
    parser.add_argument("--out_splits", type=str, default="data/splits.csv")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    healthy_overview = load_overview(Path(args.healthy) / "overview.csv")
    dysphonia_overview = load_overview(Path(args.dysphonia) / "overview.csv")

    print("Scanning healthy...")
    healthy_entries = scan_dataset(args.healthy, label=0, overview=healthy_overview)
    print(f"  {len(healthy_entries)} nsp files found")

    print("Scanning dysphonia...")
    dys_entries = scan_dataset(args.dysphonia, label=1, overview=dysphonia_overview)
    print(f"  {len(dys_entries)} nsp files found")

    all_entries = healthy_entries + dys_entries

    # write manifest
    out_manifest = Path(args.out_manifest)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["filepath", "aufnahme_id", "sprecher_id", "gender",
                  "diagnose", "pathologien", "task", "label"]
    with open(out_manifest, "w", newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_entries)
    print(f"\nManifest written: {out_manifest} ({len(all_entries)} rows)")

    # speaker-level split
    split_map = speaker_level_split(all_entries, args.train_ratio, args.val_ratio, args.seed)
    out_splits = Path(args.out_splits)
    with open(out_splits, "w", newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["sprecher_id", "split"])
        for sp, split in split_map.items():
            writer.writerow([sp, split])
    print(f"Splits written: {out_splits}")

    # summary stats
    print("\n=== Summary ===")
    n_speakers_healthy = len(set(e["sprecher_id"] for e in healthy_entries))
    n_speakers_dys = len(set(e["sprecher_id"] for e in dys_entries))
    print(f"Unique speakers - healthy: {n_speakers_healthy}, dysphonia: {n_speakers_dys}")

    gender_counts = {}
    for e in all_entries:
        key = (e["label"], e["gender"])
        gender_counts[key] = gender_counts.get(key, 0) + 1
    print(f"Gender x label file counts: {gender_counts}")

    split_counts = {"train": 0, "val": 0, "test": 0}
    for sp, split in split_map.items():
        split_counts[split] += 1
    print(f"Speaker counts per split: {split_counts}")

    task_counts = {}
    for e in all_entries:
        task_counts[e["task"]] = task_counts.get(e["task"], 0) + 1
    print(f"Task/recording-type counts: {task_counts}")

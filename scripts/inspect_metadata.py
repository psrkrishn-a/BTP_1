"""
Run locally:
    python inspect_metadata.py --healthy data/raw/healthy --dysphonia data/raw/dysphonie
Prints overview.csv columns + head, and one sample remarks .txt file, from each dataset.
"""
import argparse
import csv
from pathlib import Path

def show_csv(path, n=5):
    path = Path(path)
    if not path.exists():
        print(f"  [MISSING] {path}")
        return
    with open(path, newline='', encoding='utf-8', errors='replace') as f:
        reader = csv.reader(f)
        rows = list(reader)
    print(f"  Total rows (incl header): {len(rows)}")
    if rows:
        print(f"  Columns: {rows[0]}")
        for r in rows[1:n+1]:
            print(f"    {r}")

def show_remarks(root, n=1):
    root = Path(root)
    remarks_files = list(root.rglob("*-remarks.txt"))
    for f in remarks_files[:n]:
        print(f"  --- {f.relative_to(root)} ---")
        print("  " + f.read_text(encoding='utf-8', errors='replace').replace("\n", "\n  "))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--healthy", type=str, default="data/raw/healthy")
    parser.add_argument("--dysphonia", type=str, default="data/raw/dysphonie")
    args = parser.parse_args()

    print("=" * 60)
    print("HEALTHY overview.csv")
    print("=" * 60)
    show_csv(Path(args.healthy) / "overview.csv")
    print()
    show_remarks(args.healthy)

    print()
    print("=" * 60)
    print("DYSPHONIA overview.csv")
    print("=" * 60)
    show_csv(Path(args.dysphonia) / "overview.csv")
    print()
    show_remarks(args.dysphonia)

    # also show what's inside one speaker folder (non-remarks files)
    print()
    print("=" * 60)
    print("Sample speaker folder contents")
    print("=" * 60)
    for base in [args.healthy, args.dysphonia]:
        base = Path(base)
        subdirs = [d for d in base.iterdir() if d.is_dir()]
        if subdirs:
            d = subdirs[0]
            print(f"  {d}:")
            for item in sorted(d.rglob("*")):
                if item.is_file():
                    print(f"    {item.relative_to(base)}")

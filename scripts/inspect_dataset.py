"""
Run this LOCALLY after extracting healthy.zip and Dysphonie.zip.
Prints folder structure, file counts, sample audio properties.
Paste the output back so we can write the real loader.

Usage:
    python inspect_dataset.py --healthy data/raw/healthy --dysphonia data/raw/dysphonie
"""
import argparse
import os
from pathlib import Path
from collections import Counter

def walk_summary(root, max_show=15):
    root = Path(root)
    if not root.exists():
        print(f"  [MISSING] {root} does not exist")
        return

    all_files = list(root.rglob("*"))
    files_only = [f for f in all_files if f.is_file()]
    ext_counts = Counter(f.suffix.lower() for f in files_only)

    print(f"  Root: {root}")
    print(f"  Total files: {len(files_only)}")
    print(f"  Extensions: {dict(ext_counts)}")

    # show top-level dirs
    top_dirs = [d for d in root.iterdir() if d.is_dir()]
    print(f"  Top-level subdirs ({len(top_dirs)}): {[d.name for d in top_dirs[:20]]}")

    # show a sample of filenames (first N)
    audio_ext = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
    audio_files = [f for f in files_only if f.suffix.lower() in audio_ext]
    print(f"  Audio files found: {len(audio_files)}")
    print(f"  Sample filenames:")
    for f in audio_files[:max_show]:
        rel = f.relative_to(root)
        print(f"    {rel}")

    # look for any csv/txt/json metadata
    meta_ext = {".csv", ".txt", ".json", ".xlsx"}
    meta_files = [f for f in files_only if f.suffix.lower() in meta_ext]
    if meta_files:
        print(f"  Metadata-looking files found ({len(meta_files)}):")
        for f in meta_files[:10]:
            print(f"    {f.relative_to(root)}")

    # try reading one audio file's properties if soundfile/librosa available
    if audio_files:
        try:
            import soundfile as sf
            info = sf.info(str(audio_files[0]))
            print(f"  Sample audio info ({audio_files[0].name}): "
                  f"sr={info.samplerate}, channels={info.channels}, "
                  f"duration={info.duration:.2f}s, format={info.format}")
        except ImportError:
            print("  (install `soundfile` to see sample audio properties: pip install soundfile)")
        except Exception as e:
            print(f"  Could not read audio info: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--healthy", type=str, default="data/raw/healthy")
    parser.add_argument("--dysphonia", type=str, default="data/raw/dysphonie")
    parser.add_argument("--noise", type=str, default="data/QUT-NOISE")
    args = parser.parse_args()

    print("=" * 60)
    print("HEALTHY DATASET")
    print("=" * 60)
    walk_summary(args.healthy)

    print()
    print("=" * 60)
    print("DYSPHONIA DATASET")
    print("=" * 60)
    walk_summary(args.dysphonia)

    print()
    print("=" * 60)
    print("NOISE DATASET")
    print("=" * 60)
    walk_summary(args.noise)

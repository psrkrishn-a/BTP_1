"""
Evaluate the trained CNN checkpoint on the CLEAN (no noise) test set.
Diagnostic: isolates whether poor noisy-eval numbers are due to noise itself,
or the model just not generalizing to test speakers at all.

Usage:
    python evaluate_clean_test.py --manifest data/manifest.csv --splits data/splits.csv \
        --checkpoint checkpoints/cnn_clean.pt
"""
import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).parent / "data"))
sys.path.append(str(Path(__file__).parent / "models"))
from cnn_dataset import CNNSegmentDataset
from cnn_model import CNNPathologyDetector
from train_cnn import speaker_level_eval, collate_fn  # reuse exact same eval logic


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default="data/manifest.csv")
    parser.add_argument("--splits", type=str, default="data/splits.csv")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/cnn_clean.pt")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_ds = CNNSegmentDataset(args.manifest, args.splits, "test", cache_audio=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                              collate_fn=collate_fn)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = CNNPathologyDetector(input_shape=ckpt['input_shape']).to(device)
    model.load_state_dict(ckpt['model_state_dict'])

    acc, bal_acc, per_class, n_spk = speaker_level_eval(model, test_loader, device)
    print(f"\nCLEAN TEST SET RESULTS")
    print(f"  accuracy: {acc:.4f}")
    print(f"  balanced_accuracy: {bal_acc:.4f}")
    print(f"  per_class: {per_class}")
    print(f"  n_speakers: {n_spk}")


if __name__ == "__main__":
    main()

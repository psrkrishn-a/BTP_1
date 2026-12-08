"""
Evaluate a trained CNN checkpoint on the test set corrupted with QUT-NOISE
at a range of SNRs. Produces the "without adaptation" baseline curve
(accuracy vs SNR) - the pre-adaptation half of the paper's Fig. 2.

Usage:
    python evaluate_noisy.py \
        --manifest data/manifest.csv --splits data/splits.csv \
        --noise_dir data/QUT-NOISE --checkpoint checkpoints/cnn_clean.pt \
        --out results/noisy_eval.csv
"""
import argparse
import csv
import random
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

sys.path.append(str(Path(__file__).parent / "data"))
from nsp_loader import load_nsp
from noise_mixing import QUTNoiseBank

sys.path.append(str(Path(__file__).parent / "models"))
from cnn_model import CNNPathologyDetector


def compute_stft_feat(segment, n_fft, stft_hop, segment_len):
    if len(segment) < segment_len:
        pad = segment_len - len(segment)
        segment = np.pad(segment, (0, pad), mode='constant')
    window = np.hanning(n_fft)
    stft = np.array([
        np.fft.rfft(segment[i:i+n_fft] * window)
        for i in range(0, len(segment) - n_fft + 1, stft_hop)
    ])
    mag = np.abs(stft).T
    log_mag = np.log(mag + 1e-8)
    mean, std = log_mag.mean(), log_mag.std() + 1e-8
    return ((log_mag - mean) / std).astype(np.float32)


def segment_audio(audio, segment_len, hop_len):
    n = len(audio)
    segments = []
    if n <= segment_len:
        segments.append(audio)
    else:
        start = 0
        while start + segment_len <= n:
            segments.append(audio[start:start+segment_len])
            start += hop_len
        if start < n:
            segments.append(audio[n - segment_len:n])
    return segments


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default="data/manifest.csv")
    parser.add_argument("--splits", type=str, default="data/splits.csv")
    parser.add_argument("--noise_dir", type=str, default="data/QUT-NOISE")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/cnn_clean.pt")
    parser.add_argument("--out", type=str, default="results/noisy_eval.csv")
    parser.add_argument("--target_sr", type=int, default=16000)
    parser.add_argument("--segment_ms", type=int, default=500)
    parser.add_argument("--hop_ms", type=int, default=250)
    parser.add_argument("--stft_window_ms", type=int, default=10)
    parser.add_argument("--stft_hop_ms", type=int, default=10)
    parser.add_argument("--snrs", type=float, nargs="+",
                         default=[5.0, 7.5, 10.0, 12.5, 15.0, 17.5, 20.0, 22.5])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(args.seed)

    # load split -> test entries
    split_map = {}
    with open(args.splits, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            split_map[r['sprecher_id']] = r['split']

    entries = []
    with open(args.manifest, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if split_map.get(r['sprecher_id']) == 'test':
                entries.append(r)
    print(f"Test entries: {len(entries)}")

    noise_bank = QUTNoiseBank(args.noise_dir, target_sr=args.target_sr)
    categories = list(noise_bank.category_files.keys())

    # load model
    ckpt = torch.load(args.checkpoint, map_location=device)
    input_shape = ckpt['input_shape']
    model = CNNPathologyDetector(input_shape=input_shape).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"Loaded checkpoint (val_balanced_acc={ckpt.get('val_balanced_acc', 'NA')})")

    segment_len = int(args.target_sr * args.segment_ms / 1000)
    hop_len = int(args.target_sr * args.hop_ms / 1000)
    n_fft = int(args.target_sr * args.stft_window_ms / 1000)
    stft_hop = int(args.target_sr * args.stft_hop_ms / 1000)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    results = []

    for snr in args.snrs:
        speaker_probs = defaultdict(list)
        speaker_label = {}

        for e in entries:
            try:
                clean_audio, sr = load_nsp(e['filepath'], target_sr=args.target_sr)
            except Exception as ex:
                continue
            category = categories[rng.randint(0, len(categories) - 1)]
            noisy_audio = noise_bank.mix(clean_audio, category, snr, rng)

            segments = segment_audio(noisy_audio, segment_len, hop_len)
            feats = [compute_stft_feat(s, n_fft, stft_hop, segment_len) for s in segments]
            feats = torch.from_numpy(np.stack(feats)).unsqueeze(1).to(device)  # (N,1,F,T)

            with torch.no_grad():
                logits = model(feats)
                probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

            spk = e['sprecher_id']
            speaker_probs[spk].extend(probs.tolist())
            speaker_label[spk] = int(e['label'])

        correct, total = 0, 0
        class_correct, class_total = defaultdict(int), defaultdict(int)
        for spk, probs in speaker_probs.items():
            pred = 1 if np.mean(probs) >= 0.5 else 0
            true = speaker_label[spk]
            correct += int(pred == true)
            total += 1
            class_total[true] += 1
            class_correct[true] += int(pred == true)

        acc = correct / total if total else 0.0
        per_class = {c: class_correct[c] / class_total[c] for c in class_total}
        bal_acc = float(np.mean(list(per_class.values()))) if per_class else 0.0

        print(f"SNR={snr}dB | acc={acc:.4f} | balanced_acc={bal_acc:.4f} | n_speakers={total}")
        results.append({"snr_db": snr, "accuracy": acc, "balanced_accuracy": bal_acc,
                         "n_speakers": total})

    with open(args.out, "w", newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=["snr_db", "accuracy", "balanced_accuracy", "n_speakers"])
        writer.writeheader()
        writer.writerows(results)
    print(f"\nResults written to {args.out}")


if __name__ == "__main__":
    main()

"""
CNN Dataset — 500ms segments (250ms hop) per utterance, STFT log-magnitude input.

Design notes (deviations/decisions where paper is silent):
- Short utterances (<500ms) are zero-padded to one segment rather than dropped,
  so no recording is lost.
- STFT: 10ms Hanning window, hop=10ms ("no overlap" per paper -> hop==window).
- Normalization: per-segment z-score (mean/std), since paper says "normalization"
  without specifying exact method. Flag: revisit if results look off.
"""
import csv
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

import sys
sys.path.append(str(Path(__file__).parent))
from nsp_loader import load_nsp


class CNNSegmentDataset(Dataset):
    def __init__(self, manifest_path, splits_path, split, target_sr=16000,
                 segment_ms=500, hop_ms=250, stft_window_ms=10, stft_hop_ms=10,
                 cache_audio=False):
        self.target_sr = target_sr
        self.segment_len = int(target_sr * segment_ms / 1000)
        self.hop_len = int(target_sr * hop_ms / 1000)
        self.n_fft = int(target_sr * stft_window_ms / 1000)
        self.stft_hop = int(target_sr * stft_hop_ms / 1000)
        self.cache_audio = cache_audio
        self._audio_cache = {}

        # load split map
        split_map = {}
        with open(splits_path, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for r in reader:
                split_map[r['sprecher_id']] = r['split']

        # load manifest, filter to this split
        self.entries = []
        with open(manifest_path, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for r in reader:
                if split_map.get(r['sprecher_id']) == split:
                    self.entries.append(r)

        # build segment index: (entry_idx, segment_start_sample)
        self.segments = []
        for i, e in enumerate(self.entries):
            # we don't know duration without loading; build lazily on first access
            # instead, precompute segment count is deferred to __getitem__ approach:
            # simpler: store entry idx only, compute segments per-file at load time
            pass

        # Precompute segment offsets per file requires loading audio once.
        # For speed on first run, do a lightweight pass reading only header via nsp_loader
        # (nsp_loader reads whole file; acceptable for ~11k files, one-time cost).
        print(f"[{split}] Indexing segments for {len(self.entries)} files...")
        self.index = []  # list of (entry_idx, seg_start_sample, seg_end_sample)
        for i, e in enumerate(self.entries):
            try:
                audio, sr = load_nsp(e['filepath'], target_sr=target_sr)
            except Exception as ex:
                print(f"  WARN: failed to load {e['filepath']}: {ex}")
                continue
            if self.cache_audio:
                self._audio_cache[i] = audio
            n = len(audio)
            if n <= self.segment_len:
                self.index.append((i, 0, n))  # single padded segment
            else:
                start = 0
                while start + self.segment_len <= n:
                    self.index.append((i, start, start + self.segment_len))
                    start += self.hop_len
                # tail segment if meaningful remainder left
                if start < n:
                    self.index.append((i, n - self.segment_len, n))
        print(f"[{split}] {len(self.index)} segments from {len(self.entries)} files")

    def __len__(self):
        return len(self.index)

    def _get_audio(self, entry_idx):
        if self.cache_audio and entry_idx in self._audio_cache:
            return self._audio_cache[entry_idx]
        e = self.entries[entry_idx]
        audio, sr = load_nsp(e['filepath'], target_sr=self.target_sr)
        if self.cache_audio:
            self._audio_cache[entry_idx] = audio
        return audio

    def _compute_stft_feat(self, segment):
        # zero-pad if shorter than segment_len
        if len(segment) < self.segment_len:
            pad = self.segment_len - len(segment)
            segment = np.pad(segment, (0, pad), mode='constant')

        window = np.hanning(self.n_fft)
        stft = np.array([
            np.fft.rfft(segment[i:i+self.n_fft] * window)
            for i in range(0, len(segment) - self.n_fft + 1, self.stft_hop)
        ])  # (n_frames, n_freq_bins)
        mag = np.abs(stft).T  # (n_freq_bins, n_frames)
        log_mag = np.log(mag + 1e-8)

        # per-segment z-score normalization
        mean, std = log_mag.mean(), log_mag.std() + 1e-8
        norm = (log_mag - mean) / std
        return norm.astype(np.float32)

    def __getitem__(self, idx):
        entry_idx, start, end = self.index[idx]
        audio = self._get_audio(entry_idx)
        segment = audio[start:end]
        feat = self._compute_stft_feat(segment)  # (freq, time)
        feat = torch.from_numpy(feat).unsqueeze(0)  # (1, freq, time) channel-first

        e = self.entries[entry_idx]
        label = int(e['label'])
        speaker_id = e['sprecher_id']
        return feat, label, speaker_id


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default="data/manifest.csv")
    parser.add_argument("--splits", type=str, default="data/splits.csv")
    parser.add_argument("--split", type=str, default="train")
    args = parser.parse_args()

    ds = CNNSegmentDataset(args.manifest, args.splits, args.split)
    print(f"Dataset size: {len(ds)}")
    feat, label, spk = ds[0]
    print(f"Sample feature shape: {feat.shape}, label: {label}, speaker: {spk}")

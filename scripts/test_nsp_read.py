"""
Run locally to confirm we can read .nsp files.

Usage:
    python test_nsp_read.py --file data/raw/healthy/1020/<some_file>.nsp
    (pick any actual .nsp filename from inside a speaker folder - find one with:
     find data/raw/healthy -name "*.nsp" | head -5)
"""
import argparse
import numpy as np

def load_nsp(path, target_sr=16000):
    import parselmouth
    snd = parselmouth.Sound(str(path))
    audio = snd.values  # shape (n_channels, n_samples)
    sr = snd.sampling_frequency
    if audio.shape[0] > 1:
        audio = audio.mean(axis=0)  # downmix to mono if stereo
    else:
        audio = audio[0]
    audio = audio.astype(np.float32)

    if sr != target_sr:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    return audio, sr


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, required=True)
    args = parser.parse_args()

    audio, sr = load_nsp(args.file)
    print(f"Loaded OK.")
    print(f"  sample rate: {sr}")
    print(f"  duration: {len(audio) / sr:.2f}s")
    print(f"  shape: {audio.shape}, dtype: {audio.dtype}")
    print(f"  min/max: {audio.min():.4f} / {audio.max():.4f}")
    print(f"  first 10 samples: {audio[:10]}")

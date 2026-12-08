"""
Noise mixing per paper eq. (1):
    alpha = 10^(SNR/20) * sqrt(sum(x_i^2) / sum(n_i^2))
    noisy = x + alpha * n

Also provides QUT-NOISE loading: picks a random noise file from a given
category (street/home/car), extracts a random segment matching the target
clean utterance length (looping the noise if the utterance is longer).
"""
import random
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa


def mix_at_snr(clean, noise, snr_db):
    """
    clean, noise: 1D float32 numpy arrays, same length.
    Returns noisy signal at the specified SNR (dB).

    NOTE: paper's eq(1) OCR'd with an ambiguous/lost sign on the exponent.
    Standard SNR-mixing convention (verified by derivation: the resulting
    mixed signal's actual SNR = snr_db only with the NEGATIVE exponent
    below) requires alpha = 10^(-SNR/20) * sqrt(Ps/Pn). The positive-exponent
    version inverts the meaning of SNR entirely (higher requested SNR ->
    more noise, not less) - confirmed as the bug behind flat/chance
    accuracy across the whole SNR sweep in initial testing.
    """
    assert len(clean) == len(noise), "clean and noise must be the same length"
    signal_power = np.sum(clean ** 2)
    noise_power = np.sum(noise ** 2)
    if noise_power < 1e-12:
        return clean.copy()  # avoid div by zero on silent noise clip
    alpha = (10 ** (-snr_db / 20)) * np.sqrt(signal_power / noise_power)
    return clean + alpha * noise


def load_noise_file(path, target_sr=16000):
    audio, sr = sf.read(str(path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)  # downmix to mono
    if sr != target_sr:
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=target_sr)
    return audio.astype(np.float32)


def get_noise_segment(noise_audio, length, rng):
    """Extract a random `length`-sample segment from noise_audio, looping if needed."""
    n = len(noise_audio)
    if n >= length:
        start = rng.randint(0, n - length)
        return noise_audio[start:start + length]
    else:
        # loop the noise to cover required length
        reps = int(np.ceil(length / n))
        looped = np.tile(noise_audio, reps)
        start = rng.randint(0, len(looped) - length) if len(looped) > length else 0
        return looped[start:start + length]


class QUTNoiseBank:
    """Loads and caches QUT-NOISE wav files per category (street/home/car)."""
    def __init__(self, noise_dir, target_sr=16000):
        self.noise_dir = Path(noise_dir)
        self.target_sr = target_sr
        self.category_files = {}  # category -> list of wav paths
        self._cache = {}  # path -> loaded audio

        for wav_path in self.noise_dir.rglob("*.wav"):
            name = wav_path.stem.upper()  # e.g. HOME-LIVINGB-1, STREET-CITY-1, CAR-WINDOWNB-1
            category = name.split("-")[0]  # HOME / STREET / CAR
            self.category_files.setdefault(category, []).append(wav_path)

        print(f"QUTNoiseBank: found categories {list(self.category_files.keys())} "
              f"with counts {[(k, len(v)) for k, v in self.category_files.items()]}")

    def get_audio(self, category, rng):
        category = category.upper()
        files = self.category_files.get(category)
        if not files:
            raise ValueError(f"No noise files for category '{category}', "
                              f"available: {list(self.category_files.keys())}")
        path = files[rng.randint(0, len(files) - 1)]
        if path not in self._cache:
            self._cache[path] = load_noise_file(path, self.target_sr)
        return self._cache[path]

    def mix(self, clean, category, snr_db, rng):
        noise_audio = self.get_audio(category, rng)
        noise_seg = get_noise_segment(noise_audio, len(clean), rng)
        return mix_at_snr(clean, noise_seg, snr_db)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise_dir", type=str, default="data/QUT-NOISE")
    args = parser.parse_args()

    bank = QUTNoiseBank(args.noise_dir)
    rng = random.Random(0)

    dummy_clean = np.random.randn(16000).astype(np.float32) * 0.05
    for cat in bank.category_files.keys():
        noisy = bank.mix(dummy_clean, cat, snr_db=10, rng=rng)
        print(f"{cat}: mixed OK, shape={noisy.shape}, "
              f"clean_rms={np.sqrt(np.mean(dummy_clean**2)):.4f}, "
              f"noisy_rms={np.sqrt(np.mean(noisy**2)):.4f}")
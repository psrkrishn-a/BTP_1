"""What does the VAD call noise-only? Intervals + loudness vs whole file."""
import argparse
import numpy as np
import pandas as pd

from nsp_loader import load_nsp
from noise_mixing import QUTNoiseBank
from vad_noise import build_vad, speech_regions, noise_intervals

SR = 16000


def first(x):
    return x[0] if isinstance(x, tuple) else x


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-12)


def noisy_version(bank, clean, cat, snr, seed):
    try:
        out = bank.mix(clean, cat, snr, np.random.default_rng(seed))
    except AttributeError:
        out = bank.mix(clean, cat, snr, np.random.RandomState(seed))
    return np.asarray(first(out), dtype=np.float32)


def report(tag, wav, pipe):
    reg = speech_regions(wav, pipe)
    nz = noise_intervals(len(wav), reg)
    print(f"  [{tag}] speech:", [(round(s, 3), round(e, 3)) for s, e in reg])
    print(f"  [{tag}] noise :", [(round(s, 3), round(e, 3)) for s, e in nz])
    parts = [wav[int(s * SR):int(e * SR)] for s, e in nz]
    parts = [p for p in parts if len(p)]
    if parts:
        lvl = rms_db(np.concatenate(parts)) - rms_db(wav)
        print(f"  [{tag}] noise-interval level vs file: {lvl:.1f} dB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--noise_dir", default="data/QUT-NOISE")
    a = ap.parse_args()

    man = pd.read_csv("data/manifest.csv")
    man["group"] = np.where(man["task"] == "phrase", "phrase", "vowel")
    bank = QUTNoiseBank(a.noise_dir)
    cats = ["street", "home", "car"]

    for kind in ("pretrained", "seg3"):
        pipe = build_vad(kind)
        for grp in ("phrase", "vowel"):
            df = man[man.group == grp].sample(a.n, random_state=a.seed)
            for i, r in enumerate(df.itertuples()):
                clean = np.asarray(first(load_nsp(r.filepath, target_sr=16000)),
                                   dtype=np.float32)
                print(f"\n{kind} | {grp} | {r.filepath} | dur={len(clean)/SR:.2f}s")
                report("clean", clean, pipe)
                noisy = noisy_version(bank, clean, cats[i % 3], 5, a.seed + i)
                report(f"5dB {cats[i % 3]}", noisy, pipe)


if __name__ == "__main__":
    main()

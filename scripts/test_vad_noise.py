"""Sanity test: does the VAD find noise-only segments in noisy test signals?"""
import argparse
import numpy as np
import pandas as pd

from nsp_loader import load_nsp
from noise_mixing import QUTNoiseBank
from vad_noise import build_vad, extract_noise


def first(x):
    return x[0] if isinstance(x, tuple) else x


def noisy_version(bank, clean, cat, snr, seed):
    try:
        out = bank.mix(clean, cat, snr, np.random.default_rng(seed))
    except AttributeError:  # older RandomState-style API
        out = bank.mix(clean, cat, snr, np.random.RandomState(seed))
    return np.asarray(first(out), dtype=np.float32)


def summ(g):
    segs = [x for l in g.seg_ms for x in l]
    return pd.Series(dict(
        files=len(g),
        pct_with_noise=100 * (g.noise_ms > 0).mean(),
        mean_noise_ms=g.noise_ms.mean(),
        mean_noise_frac_pct=100 * (g.noise_ms / (g.dur_s * 1000)).mean(),
        median_seg_ms=np.median(segs) if segs else np.nan,
        min_seg_ms=min(segs) if segs else np.nan,
    ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="pretrained")
    ap.add_argument("--n", type=int, default=20, help="files per group")
    ap.add_argument("--snrs", type=float, nargs="+", default=[5, 10, 20])
    ap.add_argument("--noise_dir", default="data/QUT-NOISE")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    man = pd.read_csv("data/manifest.csv")
    man["group"] = np.where(man["task"] == "phrase", "phrase", "vowel")
    pipe = build_vad(a.kind)
    bank = QUTNoiseBank(a.noise_dir)
    cats = ["street", "home", "car"]

    rows = []
    for grp, df in man.groupby("group"):
        df = df.sample(n=min(a.n, len(df)), random_state=a.seed)
        for i, r in enumerate(df.itertuples()):
            try:
                clean = np.asarray(first(load_nsp(r.filepath, target_sr=16000)),
                                   dtype=np.float32)
            except Exception as e:
                print("skip", r.filepath, repr(e)[:80])
                continue
            dur = len(clean) / 16000
            variants = [("clean", clean, "-")]
            for snr in a.snrs:
                cat = cats[i % 3]
                variants.append((f"{snr:g}", noisy_version(bank, clean, cat, snr,
                                                           a.seed + i), cat))
            for label, wav, cat in variants:
                _, info = extract_noise(wav, pipe)
                rows.append(dict(group=grp, snr=label, cat=cat, file=r.filepath,
                                 dur_s=dur, n_segs=info["n_noise_segs"],
                                 noise_ms=info["noise_ms"], seg_ms=info["seg_ms"]))

    df = pd.DataFrame(rows)
    print(df.groupby(["group", "snr"]).apply(summ).round(1).to_string())
    print("\nmean duration (s) per group:")
    print(df.groupby("group").dur_s.mean().round(2).to_string())
    df.drop(columns="seg_ms").to_csv(f"results/vad_test_{a.kind}.csv", index=False)


if __name__ == "__main__":
    main()

"""Fig.2-style plots from pooled CV results.
python scripts/plot_results.py --models clean noisy w2v_clean w2v_noisy
Writes results/fig_tta.png and results/table_tta.csv."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TITLES = {"clean": "CNN, clean-trained", "noisy": "CNN, noise-aug trained",
          "w2v_clean": "wav2vec2, clean-trained", "w2v_noisy": "wav2vec2, noise-aug trained"}


def load(tag, variant, seed):
    files = sorted(Path(f"results/cv/{tag}_s{seed}").glob(f"fold*_{variant}/adapt_*_{variant}_phrase_seed{seed}.csv"))
    return (pd.concat([pd.read_csv(f) for f in files]), len(files)) if files else (None, 0)


def scores(df, col):
    """Speaker-level soft vote per (cat, snr); balanced acc and acc, averaged over noise types."""
    d = df[df.cat != "clean"].groupby(["cat", "snr", "spk"]).agg(
        s=(col, "sum"), n=("n_seg", "sum"), y=("label", "first")).reset_index()
    d["p"] = (d.s / d.n >= 0.5).astype(int)
    out = []
    for (cat, snr), g in d.groupby(["cat", "snr"]):
        rec = [(g.p[g.y == c] == c).mean() for c in (0, 1) if (g.y == c).any()]
        out.append(dict(cat=cat, snr=snr, bal=np.mean(rec), acc=(g.p == g.y).mean()))
    return pd.DataFrame(out).groupby("snr")[["bal", "acc"]].mean()


def clean_score(df):
    c = df[df.cat == "clean"].groupby("spk").agg(s=("base_sum", "sum"), n=("n_seg", "sum"), y=("label", "first"))
    p = (c.s / c.n >= 0.5).astype(int)
    return np.mean([(p[c.y == k] == k).mean() for k in (0, 1)]), int((c.y == 1).sum()), len(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["clean", "noisy", "w2v_clean", "w2v_noisy"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--metric", choices=["bal", "acc"], default="bal")
    a = ap.parse_args()

    panels, rows = [], []
    for m in a.models:
        nat, kn = load(m, "natural", a.seed)
        pad, kp = load(m, "padded", a.seed)
        if nat is None:
            print(f"{m}: no results, skipped")
            continue
        base, adn = scores(nat, "base_sum"), scores(nat, "adapt_sum")
        adp = scores(pad, "adapt_sum") if pad is not None else None
        cb, npath, nspk = clean_score(nat)
        panels.append((m, base, adn, adp, cb, npath, nspk, kn, kp))
        for snr in base.index:
            rows.append(dict(model=m, snr=snr, folds_nat=kn, folds_pad=kp, n_spk=nspk, n_path=npath,
                             clean_bal=round(cb, 3),
                             base_bal=round(base.bal[snr], 3), adapt_bal=round(adn.bal[snr], 3),
                             padded_bal=round(adp.bal[snr], 3) if adp is not None else np.nan,
                             base_acc=round(base.acc[snr], 3), adapt_acc=round(adn.acc[snr], 3),
                             padded_acc=round(adp.acc[snr], 3) if adp is not None else np.nan))
    if not panels:
        return
    tab = pd.DataFrame(rows)
    tab.to_csv("results/table_tta.csv", index=False)
    print(tab.to_string(index=False))

    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6), squeeze=False)
    lab = "Balanced accuracy (%)" if a.metric == "bal" else "Accuracy (%)"
    for ax, (m, base, adn, adp, cb, npath, nspk, kn, kp) in zip(axes[0], panels):
        ax.plot(base.index, 100 * base[a.metric], "o-", label="Without adaptation")
        ax.plot(adn.index, 100 * adn[a.metric], "s-", label="With adaptation")
        if adp is not None:
            ax.plot(adp.index, 100 * adp[a.metric], "^-", label="With adaptation (padded)")
        ax.axhline(100 * cb, ls="--", c="gray", lw=1, label="Clean, no adaptation")
        ax.set_title(f"{TITLES.get(m, m)}\n{nspk} spk ({npath} path), {kn} folds", fontsize=9)
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("results/fig_tta.png", dpi=200)
    print("saved results/fig_tta.png, results/table_tta.csv")


if __name__ == "__main__":
    main()

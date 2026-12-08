"""
Speaker-level k-fold CV driver (phrase-only): per fold train -> adapt (E1 natural VAD, E2 padded),
then pool all folds' test speakers for the final numbers (paper protocol: 10 folds, 80/10/10).

Folds are stratified by label x gender (round robin), fold k = test, fold k+1 = val, rest = train.

  python scripts/run_cv.py --model clean --folds 0 1 2 3 4 --gpu 0 --seed 0
  python scripts/run_cv.py --model clean --folds 5 6 7 8 9 --gpu 1 --seed 0
  python scripts/run_cv.py --model clean --summarize --seed 0
  (same with --model noisy for the noise-augmented network)

Re-running skips finished steps, so it can be restarted after an interruption.
"""
import argparse
import csv
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
PY = sys.executable


def make_folds(manifest, nfolds, seed, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    spk = {}
    for r in csv.DictReader(open(manifest, newline="", encoding="utf-8")):
        if r["task"] == "phrase":
            spk[r["sprecher_id"]] = (int(r["label"]), r["gender"])
    groups = {}
    for s, key in sorted(spk.items()):
        groups.setdefault(key, []).append(s)
    rng, fold_of, off = random.Random(seed), {}, 0
    for key in sorted(groups):
        lst = groups[key]
        rng.shuffle(lst)
        for i, s in enumerate(lst):
            fold_of[s] = (i + off) % nfolds
        off += len(lst)                      # continue the round robin -> balanced fold sizes
    paths = []
    for k in range(nfolds):
        p = outdir / f"fold{k}_splits.csv"
        tmp = outdir / f"fold{k}_splits.{os.getpid()}.tmp"      # atomic write: two drivers may start together
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["sprecher_id", "split"])
            for s, fk in sorted(fold_of.items()):
                w.writerow([s, "test" if fk == k else "val" if fk == (k + 1) % nfolds else "train"])
        os.replace(tmp, p)
        paths.append(p)
    return paths


def run(cmd, log, env):
    print("  $", " ".join(map(str, cmd)), flush=True)
    with open(log, "w") as f:
        r = subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT, env=env)
    if r.returncode != 0:
        print(f"  !! failed (see {log})", flush=True)
    return r.returncode == 0


def run_fold(a, k, split_path):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu))
    tag = f"{a.model}_s{a.seed}"
    ck = Path(f"checkpoints/cv/{tag}_fold{k}.pt")
    res = Path(f"results/cv/{tag}")
    res.mkdir(parents=True, exist_ok=True)
    ck.parent.mkdir(parents=True, exist_ok=True)
    if not ck.exists():
        cmd = [PY, HERE / "train_cnn_v2.py", "--group", "phrase", "--splits", split_path,
               "--out", ck, "--seed", a.seed, "--epochs", a.epochs]
        if a.model == "noisy":
            cmd.append("--noise_aug")
        if not run(cmd, res / f"fold{k}_train.log", env):
            return
    for variant in a.variants:
        out = res / f"fold{k}_{variant}"
        if (out / f"adapt_cnn_{variant}_phrase_seed{a.seed}_summary.csv").exists():
            continue
        cmd = [PY, HERE / "adapt_cnn.py", "--checkpoint", ck, "--manifest", "data/manifest_phrase.csv",
               "--splits", split_path, "--variant", variant, "--group", "phrase",
               "--snrs", *a.snrs, "--seed", a.seed, "--out_dir", out]
        run(cmd, res / f"fold{k}_{variant}.log", env)


def bal(pred, y, i0, i1):
    return ((pred[i0] == 0).mean() + (pred[i1] == 1).mean()) / 2


def summarize(a):
    tag = f"{a.model}_s{a.seed}"
    rng = np.random.RandomState(0)
    for variant in a.variants:
        files = sorted(Path(f"results/cv/{tag}").glob(f"fold*_{variant}/adapt_*_{variant}_phrase_seed{a.seed}.csv"))
        if not files:
            print(f"[{variant}] no results yet")
            continue
        df = pd.concat([pd.read_csv(f) for f in files])
        print(f"\n=== {a.model} | {variant} | {len(files)} folds | {df.spk.nunique()} speakers pooled ===")
        cl = df[df.cat == "clean"].groupby("spk").agg(b=("base_sum", "sum"), n=("n_seg", "sum"), y=("label", "first"))
        pc = (cl.b / cl.n >= 0.5).astype(int).values; yc = cl.y.values
        print(f"clean (no adaptation): bal_acc={bal(pc, yc, yc == 0, yc == 1):.3f} "
              f"acc={(pc == yc).mean():.3f} n_path={(yc == 1).sum()}")
        d = df[df.cat != "clean"].groupby(["spk", "cat", "snr"]).agg(
            b=("base_sum", "sum"), a=("adapt_sum", "sum"), n=("n_seg", "sum"), y=("label", "first")).reset_index()
        d["pb"] = (d.b / d.n >= 0.5).astype(int)
        d["pa"] = (d.a / d.n >= 0.5).astype(int)
        print(f"{'snr':>5} | {'base':>6} {'adapt':>6} {'delta':>7} | 95% CI delta (speaker bootstrap)")
        deltas = []
        for snr in sorted(d.snr.unique()):
            g = d[d.snr == snr]
            Pb = g.pivot(index="spk", columns="cat", values="pb").dropna().values
            Pa = g.pivot(index="spk", columns="cat", values="pa").dropna().values
            y = g.groupby("spk").y.first().loc[g.pivot(index="spk", columns="cat", values="pb").dropna().index].values
            i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]

            def score(P, j0, j1):
                return ((P[j0] == 0).mean() + (P[j1] == 1).mean()) / 2
            b0, a0 = score(Pb, i0, i1), score(Pa, i0, i1)
            bs = []
            for _ in range(1000):
                j0, j1 = rng.choice(i0, len(i0)), rng.choice(i1, len(i1))
                bs.append(score(Pa, j0, j1) - score(Pb, j0, j1))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            deltas.append(a0 - b0)
            print(f"{snr:5.1f} | {b0:6.3f} {a0:6.3f} {a0 - b0:+7.3f} | [{lo:+.3f}, {hi:+.3f}]")
        print(f"mean delta over SNRs: {np.mean(deltas):+.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--nfolds", type=int, default=10)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--snrs", nargs="+", default=["5", "10", "15", "20"])
    ap.add_argument("--variants", nargs="+", default=["natural", "padded"])
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    a.snrs = [str(s) for s in a.snrs]
    if a.summarize:
        summarize(a)
        return
    paths = make_folds(a.manifest, a.nfolds, 0, Path("data/cv"))   # fold assignment fixed across models/seeds
    for k in a.folds:
        print(f"=== fold {k} ({a.model}, seed {a.seed}, gpu {a.gpu}) ===", flush=True)
        run_fold(a, k, str(paths[k]))
    print("done")


if __name__ == "__main__":
    main()

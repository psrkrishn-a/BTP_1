"""
Test-time adaptation for the CNN (paper Sec. III + V).

For every noisy test signal:
  1. extract noise-only audio (natural: VAD on the noisy signal;
     padded: known 1 s noise pads, "oracle VAD")
  2. tile that noise, add it (random SNR from --adapt_snrs) to a random
     --val_frac of the validation utterances
  3. fine-tune the trained CNN for 1 epoch on that augmented val set
     (SGD lr 1e-4, wd 5e-4, no momentum, same class-weighted CE as training)
  4. classify the noisy test signal with base and adapted model

Speaker decision = soft vote over all segments of all of a speaker's signals.
No test labels are used for adaptation.

Examples (run from BTP_1 root):
  smoke : python scripts/adapt_cnn.py --variant natural --group phrase \
              --snrs 5 --cats street --max_files 5
  E1    : python scripts/adapt_cnn.py --variant natural --group phrase
  E2    : python scripts/adapt_cnn.py --variant padded  --group phrase
"""
import argparse
import random
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent))
from cnn_dataset import CNNSegmentDataset
from cnn_model import CNNPathologyDetector
from noise_mixing import QUTNoiseBank, get_noise_segment

SR, SEG, NFFT, HOP = 16000, 8000, 160, 160   # 500 ms segment, 10 ms Hann, no overlap
PAD = SR                                     # 1 s pads for the padded variant


def seed_of(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF


# ---------------------------------------------------------------- features
def make_feats(audio, starts, win):
    """GPU re-implementation of CNNSegmentDataset._compute_stft_feat.
    audio: 1D float tensor, starts: LongTensor of segment starts -> (S,1,81,50)."""
    a = F.pad(audio, (0, SEG))                       # zero pad (short utts / tails)
    idx = starts[:, None] + torch.arange(SEG, device=audio.device)[None, :]
    frames = a[idx].unfold(1, NFFT, HOP)             # (S, 50, 160)
    spec = torch.fft.rfft(frames * win, dim=-1).abs()
    lm = torch.log(spec + 1e-8).transpose(1, 2)      # (S, 81, 50)
    m = lm.mean(dim=(1, 2), keepdim=True)
    s = lm.std(dim=(1, 2), keepdim=True, unbiased=False) + 1e-8
    return ((lm - m) / s).unsqueeze(1)


def collect(ds, dev):
    """Group dataset segment index by utterance; audio comes from ds._audio_cache."""
    starts = {}
    for i, s, _e in ds.index:
        starts.setdefault(i, []).append(s)
    out = []
    for i, st in starts.items():
        e = ds.entries[i]
        a = np.asarray(ds._audio_cache[i], dtype=np.float32)
        out.append(dict(
            i=i, np=a, audio=torch.from_numpy(a).to(dev),
            starts=torch.tensor(st, dtype=torch.long, device=dev),
            label=int(e["label"]), spk=e["sprecher_id"], task=e["task"],
            path=e["filepath"]))
    return out


# ------------------------------------------------------------------ noise
def tile_to(noise, n):
    return noise.repeat(-(-n // noise.numel()))[:n]


def mix_gpu(x, noise, snr_db):
    """Paper eq.(1) with the corrected sign; noise tiled to len(x). None if noise silent."""
    n = tile_to(noise, x.numel())
    pn = n.pow(2).mean()
    if pn < 1e-12:
        return None
    alpha = 10 ** (-snr_db / 20) * torch.sqrt(x.pow(2).mean() / pn)
    return x + alpha * n


def make_noisy(variant, clean, bank, cat, snr, rng, pipe):
    """Return (noisy_signal_for_classification, noise_only_audio_for_adaptation)."""
    if variant == "natural":
        from vad_noise import extract_noise
        noisy = np.asarray(bank.mix(clean, cat, snr, rng), dtype=np.float32)
        noise, _ = extract_noise(noisy, pipe)
        return noisy, noise
    # padded: 1 s of the same noise before and after the signal (oracle noise-only parts)
    L = len(clean)
    seg = get_noise_segment(bank.get_audio(cat, rng), L + 2 * PAD, rng)
    core_pow = float(np.sum(seg[PAD:PAD + L] ** 2))
    if core_pow < 1e-12:
        return clean.copy(), np.zeros(0, np.float32)
    alpha = 10 ** (-snr / 20) * np.sqrt(np.sum(clean ** 2) / core_pow)
    padded = np.concatenate([np.zeros(PAD, np.float32), clean, np.zeros(PAD, np.float32)])
    padded = (padded + alpha * seg).astype(np.float32)
    noise = np.concatenate([padded[:PAD], padded[-PAD:]])
    return padded[PAD:-PAD], noise


# ------------------------------------------------------------- model utils
@torch.no_grad()
def seg_probs(model, feats, bs=512):
    model.eval()
    tot, n = 0.0, 0
    for k in range(0, feats.shape[0], bs):
        p = torch.softmax(model(feats[k:k + bs]), dim=1)[:, 1]
        tot += p.sum().item()
        n += p.numel()
    return tot, n


def adapt_model(work, base_sd, val, val_labels, noise, a, weight, win, rs, gen):
    """1 epoch on val set; a val_frac of the utterances get the test noise added."""
    U = len(val)
    aug = set(rs.choice(U, size=int(round(a.val_frac * U)), replace=False).tolist())
    parts = []
    with torch.no_grad():
        for j, u in enumerate(val):
            f = u["feats"]
            if j in aug:
                m = mix_gpu(u["audio"], noise, float(rs.choice(a.adapt_snrs)))
                if m is not None:
                    f = make_feats(m, u["starts"], win)
            parts.append(f)
        X = torch.cat(parts)
    work.load_state_dict(base_sd)
    work.train()
    opt = torch.optim.SGD(work.parameters(), lr=a.adapt_lr, weight_decay=a.adapt_wd)
    perm = torch.randperm(X.shape[0], generator=gen).to(X.device)
    for k in range(0, X.shape[0], a.batch_size):
        b = perm[k:k + a.batch_size]
        opt.zero_grad()
        F.cross_entropy(work(X[b]), val_labels[b], weight=weight).backward()
        opt.step()
    work.eval()
    return work


# ----------------------------------------------------------------- summary
def summarize(df):
    out = []
    for (cat, snr), g in df.groupby(["cat", "snr"]):
        for name, col in (("base", "base_sum"), ("adapt", "adapt_sum")):
            sp = g.groupby("spk").agg(s=(col, "sum"), n=("n_seg", "sum"), y=("label", "first"))
            pred = (sp.s / sp.n >= 0.5).astype(int)
            accs = [(pred[sp.y == c] == c).mean() for c in (0, 1) if (sp.y == c).any()]
            out.append(dict(cat=cat, snr=snr, method=name, acc=(pred == sp.y).mean(),
                            bal_acc=float(np.mean(accs)), n_spk=len(sp), n_path=int((sp.y == 1).sum())))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--checkpoint", default="checkpoints/cnn_clean.pt")
    ap.add_argument("--variant", choices=["natural", "padded"], default="natural")
    ap.add_argument("--group", choices=["phrase", "all"], default="phrase")
    ap.add_argument("--vad", default="seg3")
    ap.add_argument("--noise_dir", default="data/QUT-NOISE")
    ap.add_argument("--noise_session", default="2",
                    help="use only QUT files ending -<session> (train noise would use 1); 'all' = no filter")
    ap.add_argument("--cats", nargs="+", default=["street", "home", "car"])
    ap.add_argument("--snrs", type=float, nargs="+", default=[5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5])
    ap.add_argument("--adapt_snrs", type=float, nargs="+", default=[5, 10, 15, 20])
    ap.add_argument("--val_frac", type=float, default=0.5)
    ap.add_argument("--adapt_lr", type=float, default=1e-4)
    ap.add_argument("--adapt_wd", type=float, default=5e-4)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_files", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out_dir", default="results")
    a = ap.parse_args()

    dev = torch.device(a.device)
    win = torch.hann_window(NFFT, periodic=False, device=dev)    # == np.hanning(NFFT)

    ckpt = torch.load(a.checkpoint, map_location=dev, weights_only=False)
    base = CNNPathologyDetector(input_shape=ckpt["input_shape"]).to(dev)
    base.load_state_dict(ckpt["model_state_dict"])
    base.eval()
    base_sd = {k: v.clone() for k, v in base.state_dict().items()}
    work = CNNPathologyDetector(input_shape=ckpt["input_shape"]).to(dev)

    val_ds = CNNSegmentDataset(a.manifest, a.splits, "val", cache_audio=True)
    test_ds = CNNSegmentDataset(a.manifest, a.splits, "test", cache_audio=True)
    val, test = collect(val_ds, dev), collect(test_ds, dev)

    with torch.no_grad():
        for u in val:
            u["feats"] = make_feats(u["audio"], u["starts"], win)
        # self-check vs the CPU feature code used in training
        f0, _, _ = val_ds[0]
        i0, s0, _ = val_ds.index[0]
        u0 = next(u for u in val if u["i"] == i0)
        mine = make_feats(u0["audio"], torch.tensor([s0], device=dev), win)[0]
        print(f"feature self-check max|diff| = {(mine.cpu() - f0).abs().max().item():.2e}")
    val_labels = torch.cat([torch.full((len(u["starts"]),), u["label"], dtype=torch.long)
                            for u in val]).to(dev)
    n1 = int(val_labels.sum()); n0 = len(val_labels) - n1
    w = torch.tensor([1.0 / max(n0, 1), 1.0 / max(n1, 1)])
    weight = (w / w.sum() * 2).to(dev)          # same formula as train_cnn (val distribution)
    print(f"val segments: {len(val_labels)} (class0={n0}, class1={n1}); CE weight={weight.tolist()}")

    sel = [u for u in test if a.group == "all" or u["task"] == "phrase"]
    if a.max_files:
        sel = random.Random(0).sample(sel, min(a.max_files, len(sel)))   # random: manifest lists healthy first
    print(f"test signals: {len(sel)} | speakers: {len({u['spk'] for u in sel})}")

    bank = QUTNoiseBank(a.noise_dir)
    if a.noise_session != "all":
        bank.category_files = {c: [p for p in v if p.stem.endswith("-" + a.noise_session)]
                               for c, v in bank.category_files.items()}
    pipe = None
    if a.variant == "natural":
        from vad_noise import build_vad
        pipe = build_vad(a.vad)
        torch.backends.cudnn.allow_tf32 = True   # pyannote disables it; restore PyTorch default

    rows = []
    out_csv = Path(a.out_dir) / f"adapt_cnn_{a.variant}_{a.group}_seed{a.seed}.csv"
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    for n, u in enumerate(tqdm(sel)):
        meta = dict(path=u["path"], spk=u["spk"], label=u["label"], task=u["task"])
        sb, nb = seg_probs(base, make_feats(u["audio"], u["starts"], win))
        rows.append(dict(meta, cat="clean", snr=-1.0, base_sum=sb, adapt_sum=sb, n_seg=nb,
                         noise_ms=0.0, skipped=1))
        for cat in a.cats:
            for snr in a.snrs:
                rng = random.Random(seed_of(a.seed, u["path"], cat, snr))
                noisy, noise = make_noisy(a.variant, u["np"], bank, cat, snr, rng, pipe)
                f = make_feats(torch.from_numpy(noisy).to(dev), u["starts"], win)
                sb, nb = seg_probs(base, f)
                skipped, sa = 1, sb
                if noise.size > 0:
                    nz = torch.from_numpy(np.asarray(noise, np.float32)).to(dev)
                    if nz.pow(2).mean() > 1e-12:
                        rs = np.random.RandomState(seed_of(a.seed, u["path"], cat, snr, "aug"))
                        gen = torch.Generator().manual_seed(seed_of(a.seed, u["path"], cat, snr, "g"))
                        adapt_model(work, base_sd, val, val_labels, nz, a, weight, win, rs, gen)
                        sa, _ = seg_probs(work, f)
                        skipped = 0
                rows.append(dict(meta, cat=cat, snr=float(snr), base_sum=sb, adapt_sum=sa,
                                 n_seg=nb, noise_ms=1000.0 * noise.size / SR, skipped=skipped))
        if (n + 1) % 10 == 0:
            pd.DataFrame(rows).to_csv(out_csv, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    res = summarize(df)
    res.to_csv(str(out_csv).replace(".csv", "_summary.csv"), index=False)

    noisy_res = res[res.cat != "clean"]
    tab = noisy_res.groupby(["snr", "method"])[["acc", "bal_acc"]].mean().unstack().round(3)
    print(f"\n=== {a.variant} | {a.group} | seed {a.seed} (mean over noise types {a.cats}) ===")
    print(tab.to_string())
    clean = res[res.cat == "clean"].set_index("method")
    print(f"\nclean (no noise, no adaptation): acc={clean.loc['base', 'acc']:.3f} "
          f"bal_acc={clean.loc['base', 'bal_acc']:.3f} "
          f"n_spk={int(clean.loc['base', 'n_spk'])} n_path={int(clean.loc['base', 'n_path'])}")
    nz = df[df.cat != "clean"]
    print(f"adaptation skipped (no usable noise): {100 * nz.skipped.mean():.1f}% | "
          f"mean noise_ms={nz.noise_ms.mean():.1f}")
    print(f"saved: {out_csv}")


if __name__ == "__main__":
    main()

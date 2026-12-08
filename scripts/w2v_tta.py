"""
wav2vec2-based detector + test-time adaptation (paper Sec. II, III, IV-E), phrase-only, one CV fold.
Frozen facebook/wav2vec2-base, layer-10 hidden states mean-pooled -> Linear 768-256 (+ReLU, dropout 0.5) -> 2.
Initial training: Adam (lr --lr, paper 0.1), wd 5e-4, ReduceLROnPlateau(max val bal acc, 5, 0.5),
stop at lr < 1e-4*lr0 or 100 epochs. Adaptation: 1 epoch Adam lr 0.01, wd 5e-4, on the val set with
--val_frac of utterances mixed with the test signal's noise. Output CSVs match adapt_cnn.py (n_seg = 1).

python scripts/w2v_tta.py --fold 5 --model clean --train_only            # quick check
python scripts/w2v_tta.py --fold 5 --model clean                          # full fold
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent))
from nsp_loader import load_nsp
from noise_mixing import QUTNoiseBank, get_noise_segment
from adapt_cnn import make_noisy, mix_gpu, seed_of

SR = 16000
CATS = ["street", "home", "car"]
TRAIN_SNRS = [5, 10, 15, 20]


def first(x):
    return x[0] if isinstance(x, tuple) else x


class Head(nn.Module):
    def __init__(self, relu=True):
        super().__init__()
        act = [nn.ReLU()] if relu else []
        self.net = nn.Sequential(nn.Linear(768, 256), *act, nn.Dropout(0.5), nn.Linear(256, 2))

    def forward(self, x):
        return self.net(x)


class Embedder:
    def __init__(self, dev, layer=10):
        from transformers import Wav2Vec2Model
        self.m = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base").to(dev).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.dev, self.layer = dev, layer

    @torch.no_grad()
    def __call__(self, wav):
        x = torch.as_tensor(np.asarray(wav, np.float32) if not torch.is_tensor(wav) else wav,
                            dtype=torch.float32, device=self.dev)
        x = (x - x.mean()) / (x.std() + 1e-7)
        h = self.m(x[None], output_hidden_states=True).hidden_states[self.layer]  # [0]=CNN feats, [10]=10th layer
        return h.mean(1)[0]


def load_split(manifest, splits):
    man = pd.read_csv(manifest, dtype={"sprecher_id": str})
    man = man[man.task == "phrase"]
    sp = pd.read_csv(splits, dtype={"sprecher_id": str})
    man = man.merge(sp, on="sprecher_id")
    out = {}
    for s, g in man.groupby("split"):
        out[s] = [dict(path=r.filepath, spk=r.sprecher_id, label=int(r.label), task=r.task,
                       np=np.asarray(first(load_nsp(r.filepath, target_sr=SR)), np.float32))
                  for r in g.itertuples()]
    return out


def session_bank(noise_dir, session):
    b = QUTNoiseBank(noise_dir)
    b.category_files = {c: [p for p in v if p.stem.endswith("-" + session)]
                        for c, v in b.category_files.items()}
    return b


def add_noise(x, bank, rng):
    cat, snr = rng.choice(CATS), rng.choice(TRAIN_SNRS)
    n = np.asarray(get_noise_segment(bank.get_audio(cat, rng), len(x), rng), np.float32)
    pn = float(np.mean(n ** 2))
    if pn < 1e-12:
        return x
    return (x + 10 ** (-snr / 20) * np.sqrt(np.mean(x ** 2) / pn) * n).astype(np.float32)


def bal_acc(p, y):
    return float(np.mean([(p[y == c] == c).mean() for c in (0, 1) if (y == c).any()]))


@torch.no_grad()
def prob(h, e):
    h.eval()
    return torch.softmax(h(e[None]), 1)[0, 1].item()


def train_head(Etr, ytr, Eva, yva, a, dev):
    torch.manual_seed(a.seed)
    head = Head(not a.no_relu).to(dev)
    n1 = int(ytr.sum()); n0 = len(ytr) - n1
    w = torch.tensor([1.0 / max(n0, 1), 1.0 / max(n1, 1)])
    w = (w / w.sum() * 2).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=a.lr, weight_decay=5e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=5, factor=0.5)
    g = torch.Generator().manual_seed(a.seed)
    rng = random.Random(a.seed)
    N, stack = len(ytr), torch.stack(Etr)
    best, best_sd, best_ep = -1.0, None, 0
    for ep in range(100):
        if len(Etr) > 1:
            pick = torch.tensor([0 if rng.random() >= 0.5 else rng.randrange(1, len(Etr)) for _ in range(N)],
                                device=dev)
            X = stack[pick, torch.arange(N, device=dev)]
        else:
            X = Etr[0]
        head.train()
        perm = torch.randperm(N, generator=g).to(dev)
        tot = 0.0
        for k in range(0, N, a.batch_size):
            b = perm[k:k + a.batch_size]
            opt.zero_grad()
            loss = F.cross_entropy(head(X[b]), ytr[b], weight=w)
            loss.backward()
            opt.step()
            tot += loss.item()
        head.eval()
        with torch.no_grad():
            v = bal_acc(head(Eva).argmax(1).cpu().numpy(), yva.cpu().numpy())
        sch.step(v)
        if ep % 10 == 0:
            print(f"  ep {ep + 1:3d} loss {tot / max(1, -(-N // a.batch_size)):.4f} val bal {v:.3f} "
                  f"lr {opt.param_groups[0]['lr']:.2e}", flush=True)
        if v > best:
            best, best_ep = v, ep
            best_sd = {k: t.clone() for k, t in head.state_dict().items()}
        if opt.param_groups[0]["lr"] < a.lr * 1e-4:
            break
    head.load_state_dict(best_sd)
    print(f"  stopped ep {ep + 1}, best ep {best_ep + 1}, val bal {best:.3f}")
    return head, w


def adapt(work, head_sd, Eva, yva, val, noise, emb, a, w, rs, g, dev):
    U = len(val)
    X = Eva.clone()
    for j in rs.choice(U, size=int(round(a.val_frac * U)), replace=False):
        m = mix_gpu(val[j]["t"], noise, float(rs.choice(a.adapt_snrs)))
        if m is not None:
            X[j] = emb(m)
    work.load_state_dict(head_sd)
    work.train()
    opt = torch.optim.Adam(work.parameters(), lr=a.adapt_lr, weight_decay=5e-4)
    perm = torch.randperm(U, generator=g).to(dev)
    for k in range(0, U, a.batch_size):
        b = perm[k:k + a.batch_size]
        opt.zero_grad()
        F.cross_entropy(work(X[b]), yva[b], weight=w).backward()
        opt.step()
    work.eval()
    return work


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--model", choices=["clean", "noisy"], default="clean")
    ap.add_argument("--manifest", default="data/manifest_phrase.csv")
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--adapt_lr", type=float, default=0.01)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--val_frac", type=float, default=0.5)
    ap.add_argument("--adapt_snrs", type=float, nargs="+", default=[5, 10, 15, 20])
    ap.add_argument("--snrs", type=float, nargs="+", default=[5, 10, 15, 20])
    ap.add_argument("--variants", nargs="+", default=["natural", "padded"])
    ap.add_argument("--cats", nargs="+", default=CATS)
    ap.add_argument("--n_noisy", type=int, default=4)
    ap.add_argument("--no_relu", action="store_true")
    ap.add_argument("--vad", default="seg3")
    ap.add_argument("--noise_dir", default="data/QUT-NOISE")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="suffix for result folder, e.g. _lr1e-3")
    ap.add_argument("--train_only", action="store_true")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_split(a.manifest, f"data/cv/fold{a.fold}_splits.csv")
    tr, va, te = data["train"], data["val"], data["test"]
    print(f"fold {a.fold}: train {len(tr)} / val {len(va)} / test {len(te)} utts; "
          f"path in test {sum(u['label'] for u in te)}")
    emb = Embedder(dev)
    E = lambda us: torch.stack([emb(u["np"]) for u in us])
    ytr = torch.tensor([u["label"] for u in tr], device=dev)
    yva = torch.tensor([u["label"] for u in va], device=dev)
    for u in va:
        u["t"] = torch.from_numpy(u["np"]).to(dev)

    Etr, Eva = [E(tr)], E(va)
    Esel = Eva
    if a.model == "noisy":
        tb = session_bank(a.noise_dir, "1")
        rng = random.Random(a.seed + 1)
        Etr += [torch.stack([emb(add_noise(u["np"], tb, rng)) for u in tr]) for _ in range(a.n_noisy)]
        vr = random.Random(1234)
        Esel = torch.stack([emb(add_noise(u["np"], tb, vr)) for u in va])

    head, w = train_head(Etr, ytr, Esel, yva, a, dev)
    Ete = E(te)
    yte = np.array([u["label"] for u in te])
    with torch.no_grad():
        pte = head(Ete).argmax(1).cpu().numpy()
    print(f"CLEAN TEST fold {a.fold}: bal {bal_acc(pte, yte):.3f} acc {(pte == yte).mean():.3f} "
          f"healthy {(pte[yte == 0] == 0).mean():.2f} path {(pte[yte == 1] == 1).mean():.2f}")
    if a.train_only:
        return

    head_sd = {k: t.clone() for k, t in head.state_dict().items()}
    work = Head(not a.no_relu).to(dev)
    bank = session_bank(a.noise_dir, "2")
    pipe = None
    if "natural" in a.variants:
        from vad_noise import build_vad
        pipe = build_vad(a.vad)
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True

    root = Path(f"results/cv/w2v_{a.model}{a.tag}_s{a.seed}")
    for variant in a.variants:
        out = root / f"fold{a.fold}_{variant}"
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, u in enumerate(tqdm(te, desc=variant)):
            meta = dict(path=u["path"], spk=u["spk"], label=u["label"], task=u["task"])
            pc = prob(head, Ete[i])
            rows.append(dict(meta, cat="clean", snr=-1.0, base_sum=pc, adapt_sum=pc, n_seg=1,
                             noise_ms=0.0, skipped=1))
            for cat in a.cats:
                for snr in a.snrs:
                    rng = random.Random(seed_of(a.seed, u["path"], cat, snr))
                    noisy, noise = make_noisy(variant, u["np"], bank, cat, snr, rng, pipe)
                    et = emb(noisy)
                    sb = prob(head, et)
                    sa, skipped = sb, 1
                    if noise.size > 0:
                        nz = torch.from_numpy(np.asarray(noise, np.float32)).to(dev)
                        if nz.pow(2).mean() > 1e-12:
                            rs = np.random.RandomState(seed_of(a.seed, u["path"], cat, snr, "aug"))
                            g = torch.Generator().manual_seed(seed_of(a.seed, u["path"], cat, snr, "g"))
                            adapt(work, head_sd, Eva, yva, va, nz, emb, a, w, rs, g, dev)
                            sa, skipped = prob(work, et), 0
                    rows.append(dict(meta, cat=cat, snr=float(snr), base_sum=sb, adapt_sum=sa, n_seg=1,
                                     noise_ms=1000.0 * noise.size / SR, skipped=skipped))
        pd.DataFrame(rows).to_csv(out / f"adapt_w2v_{variant}_phrase_seed{a.seed}.csv", index=False)
        print(f"saved {out}")


if __name__ == "__main__":
    main()

"""mm.py - multimodal learning on KITTI RGB + LiDAR depth, first-pass convergence check (S).

    python p3/mm.py --model moddrop     # moddrop mmformer m3ae | perceiver_io | fourm
Task: multi-label presence of Car / Pedestrian / Cyclist in a frame from RGB (96 x 320) + projected LiDAR depth
(data/kmm.npz, p3/prep_p3mm.py; KITTI_5k train list -> train, val list -> test). Metric: macro average precision.
- Missing-modality methods (ModDrop, mmFormer, M3AE): mean of the test mAP with both modalities, RGB only and depth
  only. Reference: an early-fusion CNN (RGB-D channels) of the same budget trained on complete data, evaluated the
  same way (missing modality = zeros). Pass: loss decreased and above it.
- Perceiver IO: test mAP with both modalities. Reference: class prevalence (chance AP). Pass: loss decreased and above.
- 4M: masked multimodal pre-training (no labels), then a linear probe on frozen features. Reference: the same probe
  on the randomly initialised encoder. Pass: pre-training loss decreased and probe mAP above it.
Registry 14.8 names AVMNIST for the missing-modality S check; that kit is not on this server, so a KITTI RGB-D task
with the same protocol (drop a modality at test) is used.
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import DATA, finish, loss_decreased, make_run, seed  # noqa: E402
from sslkit import patchify  # noqa: E402

NOTES = {
    "moddrop": "ModDrop (Neverova et al. 2016): modality-specific CNN encoders, late fusion, modality dropout (each "
               "modality dropped with p 0.25, never both) during training",
    "mmformer": "mmFormer (Zhang et al. 2022): modality-specific conv encoders + intra-modal transformers, inter-modal "
                "transformer over the tokens of the present modalities (attention mask), random missing subsets in "
                "training. Workshop: classification head instead of the segmentation decoder",
    "m3ae": "M3AE (Liu et al. 2023): masked multimodal autoencoding with random modality dropping (patch mask 50 %), "
            "a learned substitute input for a missing modality (model inversion), then fine-tuning with random "
            "missing modalities; the logged S loss is the fine-tuning stage",
    "perceiver_io": "Perceiver IO (Jaegle et al. 2022): 64 x 128 latent array, cross-attention to RGB and depth patch "
                    "tokens (8 x 8, Fourier position features, modality embedding), 4 latent self-attention layers, "
                    "a query cross-attention decoder for the 3 outputs",
    "fourm": "4M (Mizrahi et al. 2023) reduced: modalities tokenised by k-means codebooks (RGB 16 x 16 patches -> 512 "
             "codes, depth patches -> 256), a random visible token budget across modalities, encoder-decoder "
             "transformer predicting the discrete tokens of masked patches",
}
MISS = ("moddrop", "mmformer", "m3ae")
H, W, NC = 96, 320, 3


def ap_macro(scores, y):
    from sklearn.metrics import average_precision_score
    v = [average_precision_score(y[:, c], scores[:, c]) for c in range(y.shape[1]) if 0 < y[:, c].sum() < len(y)]
    return float(np.mean(v)) if v else 0.0


def enc_cnn(cin):
    c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.BatchNorm2d(o), nn.ReLU())  # noqa: E731
    return nn.Sequential(c(cin, 32), c(32, 64), c(64, 128), c(128, 128))                      # 6 x 20


class EarlyFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = enc_cnn(4)
        self.head = nn.Linear(128, NC)

    def forward(self, rgb, dep, has=None):
        return self.head(self.f(torch.cat([rgb, dep], 1)).mean((2, 3)))


class LateFusion(nn.Module):                                       # ModDrop
    def __init__(self):
        super().__init__()
        self.fr, self.fd = enc_cnn(3), enc_cnn(1)
        self.head = nn.Linear(256, NC)

    def forward(self, rgb, dep, has):
        a = self.fr(rgb).mean((2, 3)) * has[:, :1]
        b = self.fd(dep).mean((2, 3)) * has[:, 1:]
        return self.head(torch.cat([a, b], 1))


def tblock(d, n):
    return nn.ModuleList([nn.TransformerEncoderLayer(d, 4, 2 * d, 0.0, "gelu", batch_first=True, norm_first=True)
                          for _ in range(n)])


class MMFormer(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.fr, self.fd = enc_cnn(3), enc_cnn(1)
        self.intra = nn.ModuleList([tblock(d, 1), tblock(d, 1)])
        self.inter = tblock(d, 2)
        self.pos = nn.Parameter(torch.randn(1, 120, d) * 0.02)
        self.mod = nn.Parameter(torch.zeros(2, 1, 1, d))
        self.head = nn.Linear(d, NC)

    def forward(self, rgb, dep, has):
        toks = []
        for k, (f, x) in enumerate(((self.fr, rgb), (self.fd, dep))):
            t = f(x).flatten(2).transpose(1, 2) + self.pos + self.mod[k]
            for b in self.intra[k]:
                t = b(t)
            toks.append(t)
        t = torch.cat(toks, 1)
        pad = torch.cat([(has[:, :1] == 0).expand(-1, 120), (has[:, 1:] == 0).expand(-1, 120)], 1)
        for b in self.inter:
            t = b(t, src_key_padding_mask=pad)
        keep = (~pad).float()[..., None]
        return self.head((t * keep).sum(1) / keep.sum(1).clamp_min(1))


def fourier(n_h, n_w, bands, dev):
    y, x = torch.meshgrid(torch.linspace(-1, 1, n_h, device=dev), torch.linspace(-1, 1, n_w, device=dev), indexing="ij")
    f = torch.arange(1, bands + 1, device=dev).float() * torch.pi
    p = torch.stack([x.flatten(), y.flatten()], 1)
    e = (p[:, :, None] * f).flatten(1)
    return torch.cat([p, e.sin(), e.cos()], 1)                           # P, 2 + 4 bands


class PerceiverIO(nn.Module):
    def __init__(self, d=128, n_lat=64, dev="cpu"):
        super().__init__()
        self.register_buffer("pe", fourier(12, 40, 8, dev))
        self.inr = nn.Linear(8 * 8 * 3 + self.pe.shape[1], d)
        self.ind = nn.Linear(8 * 8 + self.pe.shape[1], d)
        self.mod = nn.Parameter(torch.zeros(2, 1, 1, d))
        self.lat = nn.Parameter(torch.randn(1, n_lat, d) * 0.02)
        self.xattn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.self_ = tblock(d, 4)
        self.q = nn.Parameter(torch.randn(1, NC, d) * 0.02)
        self.dec = nn.MultiheadAttention(d, 4, batch_first=True)
        self.out = nn.Linear(d, 1)

    def forward(self, rgb, dep, has=None):
        n = len(rgb)
        pe = self.pe[None].expand(n, -1, -1)
        tr = self.inr(torch.cat([patchify(rgb, 8), pe], 2)) + self.mod[0]
        td = self.ind(torch.cat([patchify(dep, 8), pe], 2)) + self.mod[1]
        x = torch.cat([tr, td], 1)
        z = self.lat.expand(n, -1, -1)
        z = z + self.xattn(z, x, x)[0]
        for b in self.self_:
            z = b(z)
        o = self.dec(self.q.expand(n, -1, -1), z, z)[0]
        return self.out(o)[..., 0]


class FourM(nn.Module):
    def __init__(self, d=192, k=(512, 256)):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(k[0], d), nn.Embedding(k[1], d)])
        self.pos = nn.Parameter(torch.randn(1, 120, d) * 0.02)
        self.mod = nn.Parameter(torch.zeros(2, 1, 1, d))
        self.enc = tblock(d, 6)
        self.norm = nn.LayerNorm(d)
        self.dq = nn.Parameter(torch.zeros(2, 1, 1, d))
        self.dec = nn.ModuleList([nn.TransformerDecoderLayer(d, 4, 2 * d, 0.0, "gelu", batch_first=True,
                                                             norm_first=True) for _ in range(2)])
        self.out = nn.ModuleList([nn.Linear(d, k[0]), nn.Linear(d, k[1])])

    def encode(self, codes, keep):
        """codes: [N, 120] x 2; keep: bool [N, 240] visible tokens (same count per row)."""
        t = torch.cat([self.emb[m](codes[m]) + self.pos + self.mod[m] for m in range(2)], 1)
        k = keep.float().argsort(1, descending=True)[:, : int(keep[0].sum())]
        t = torch.gather(t, 1, k[..., None].expand(-1, -1, t.shape[2]))
        for b in self.enc:
            t = b(t)
        return self.norm(t)

    def forward(self, codes, keep):
        mem = self.encode(codes, keep)
        q = torch.cat([self.pos + self.dq[m] for m in range(2)], 1).expand(len(mem), -1, -1)
        for b in self.dec:
            q = b(q, mem)
        return self.out[0](q[:, :120]), self.out[1](q[:, 120:])


def kmeans(x, k, iters=15, seed_=777):
    g = torch.Generator(device="cpu").manual_seed(seed_)
    c = x[torch.randperm(len(x), generator=g)[:k].to(x.device)].clone()
    for _ in range(iters):
        a = torch.cdist(x, c).argmin(1)
        for j in range(k):
            if (a == j).any():
                c[j] = x[a == j].mean(0)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max-min", type=float, default=90)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = a.model
    run = make_run(f"mm_{m}", "MM_A", "S-train", a.max_min)
    try:
        z = np.load(DATA / "kmm.npz")
    except FileNotFoundError as e:
        return finish(run, "blocked", f"data: {e}", notes=NOTES[m])

    def prep(split):
        rgb = torch.from_numpy(z[f"rgb_{split}"]).to(dev).permute(0, 3, 1, 2).float().div(127.5).sub(1)
        d = torch.from_numpy(z[f"depth_{split}"].astype(np.float32)).to(dev)[:, None]
        d = torch.where(d > 0, d.clamp_min(1).log() / 4, torch.zeros_like(d))
        return rgb, d, torch.from_numpy(z[f"y_{split}"]).float().to(dev)
    rtr, dtr, ytr = prep("train")
    rte, dte, yte = prep("test")
    notes = NOTES[m] + f"; {len(ytr)} train / {len(yte)} test frames, presence {ytr.mean(0).round(decimals=3).tolist()}"

    def batch():
        i = torch.from_numpy(rng.choice(len(ytr), a.bs)).to(dev)
        r, d = rtr[i], dtr[i]
        if rng.random() < 0.5:
            r, d = r.flip(-1), d.flip(-1)
        return r, d, ytr[i]

    def rand_has(n):
        h = torch.ones(n, 2, device=dev)
        u = torch.rand(n, device=dev)
        h[u < 0.25, 0] = 0
        h[(u >= 0.25) & (u < 0.5), 1] = 0
        return h

    @torch.no_grad()
    def scores(net, has_row, sub=None):
        net.eval()
        out = []
        for j in range(0, len(yte), 128):
            r, d = rte[j:j + 128], dte[j:j + 128]
            h = torch.tensor(has_row, device=dev).float().expand(len(r), -1)
            if sub is not None and has_row[0] == 0:
                r = sub.expand(len(r), -1, -1, -1)
            if sub is not None and has_row[1] == 0:
                d = sub_d.expand(len(d), -1, -1, -1)
            r = r * (h[:, :1, None, None] if sub is None else 1)
            d = d * (h[:, 1:, None, None] if sub is None else 1)
            out.append(torch.sigmoid(net(r, d, h)).cpu())
        net.train()
        return torch.cat(out).numpy()

    def eval_missing(net, sub=None):
        y = yte.cpu().numpy()
        vals = [ap_macro(scores(net, hr, sub), y) for hr in ((1, 1), (1, 0), (0, 1))]
        return float(np.mean(vals)), vals

    def train_sup(net, missing, steps, log=False, sub_params=()):
        opt = torch.optim.AdamW(list(net.parameters()) + list(sub_params), 3e-4, weight_decay=1e-4)
        for k in range(steps):
            r, d, y = batch()
            h = rand_has(len(y)) if missing else torch.ones(len(y), 2, device=dev)
            if m == "m3ae" and missing:
                r = torch.where(h[:, :1, None, None] > 0, r, sub_r.expand_as(r))
                d = torch.where(h[:, 1:, None, None] > 0, d, sub_d.expand_as(d))
                h = torch.ones_like(h)
            elif m != "mmformer":
                r, d = r * h[:, :1, None, None], d * h[:, 1:, None, None]
            loss = F.binary_cross_entropy_with_logits(net(r, d, h), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if log and k % 25 == 0:
                run.log(k, loss=loss.item())
            if log and run.out_of_time():
                break
        return net

    sub_d = None
    if m in MISS:
        ref_net = train_sup(EarlyFusion().to(dev), False, a.steps)
        ref, ref_v = eval_missing(ref_net)
        if m == "moddrop":
            net = train_sup(LateFusion().to(dev), True, a.steps, log=True)
            val, vals = eval_missing(net)
        elif m == "mmformer":
            net = train_sup(MMFormer().to(dev), True, a.steps, log=True)
            val, vals = eval_missing(net)
        else:
            sub_r = nn.Parameter(torch.zeros(1, 3, H, W, device=dev))
            sub_d = nn.Parameter(torch.zeros(1, 1, H, W, device=dev))
            ae = nn.ModuleDict(dict(enc=enc_cnn(4), dec=nn.Sequential(
                nn.ConvTranspose2d(128, 64, 4, 4), nn.ReLU(), nn.ConvTranspose2d(64, 4, 4, 4)))).to(dev)
            opt = torch.optim.AdamW(list(ae.parameters()) + [sub_r, sub_d], 3e-4)
            for k in range(a.steps // 2):                                          # masked multimodal pre-training
                r, d, _ = batch()
                h = rand_has(len(r))
                x = torch.cat([torch.where(h[:, :1, None, None] > 0, r, sub_r.expand_as(r)),
                               torch.where(h[:, 1:, None, None] > 0, d, sub_d.expand_as(d))], 1)
                pm = (torch.rand(len(r), 1, 12, 40, device=dev) < 0.5).float()
                pm = F.interpolate(pm, size=(H, W), mode="nearest")
                rec = ae["dec"](ae["enc"](x * (1 - pm)))
                tgt = torch.cat([r, d], 1)
                lr_ = (((rec - tgt) ** 2) * pm).mean()
                opt.zero_grad()
                lr_.backward()
                opt.step()
                if k % 25 == 0:
                    run.log(k, loss_pre=lr_.item())
            net = EarlyFusion().to(dev)
            net.f.load_state_dict(ae["enc"].state_dict())

            class Sub(nn.Module):                                                  # substitutes at test time
                def forward(self, r, d, h):
                    return net(r, d)
            sub_r.requires_grad_(False)
            sub_d.requires_grad_(False)
            train_sup(net, True, a.steps // 2, log=True)
            val, vals = eval_missing(Sub(), sub=sub_r)
        metric = "mean test mAP (RGB-D, RGB only, depth only)"
        notes += f"; per condition {[round(v, 3) for v in vals]}, reference {[round(v, 3) for v in ref_v]}"
    elif m == "perceiver_io":
        net = train_sup(PerceiverIO(dev=dev).to(dev), False, a.steps, log=True)
        val = ap_macro(scores(net, (1, 1)), yte.cpu().numpy())
        ref = float(yte.mean(0).mean())
        metric = "test mAP (RGB-D)"
    else:                                                                          # 4M
        with torch.no_grad():
            pr = patchify(rtr[torch.from_numpy(rng.choice(len(rtr), 300)).to(dev)], 16).reshape(-1, 768)
            pdd = patchify(dtr[torch.from_numpy(rng.choice(len(dtr), 300)).to(dev)], 16).reshape(-1, 256)
            cb_r, cb_d = kmeans(pr, 512), kmeans(pdd, 256)

        def codes(r, d):
            return (torch.cdist(patchify(r, 16), cb_r[None]).argmin(2),
                    torch.cdist(patchify(d, 16), cb_d[None]).argmin(2))
        net = FourM().to(dev)
        ref_net = copy.deepcopy(net)
        opt = torch.optim.AdamW(net.parameters(), 1.5e-4, weight_decay=0.05)
        for k in range(a.steps):
            r, d, _ = batch()
            c = codes(r, d)
            n = len(r)
            vis = 60
            keep = torch.zeros(n, 240, dtype=torch.bool, device=dev)
            keep.scatter_(1, torch.rand(n, 240, device=dev).argsort(1)[:, :vis], True)
            o_r, o_d = net(c, keep)
            mr, md = ~keep[:, :120], ~keep[:, 120:]
            loss = F.cross_entropy(o_r[mr], c[0][mr]) + F.cross_entropy(o_d[md], c[1][md])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if k % 25 == 0:
                run.log(k, loss=loss.item())
            if run.out_of_time():
                break

        @torch.no_grad()
        def feats(model, rgb, dep):
            out = []
            for j in range(0, len(rgb), 128):
                c = codes(rgb[j:j + 128], dep[j:j + 128])
                keep = torch.ones(len(c[0]), 240, dtype=torch.bool, device=dev)
                out.append(model.encode(c, keep).mean(1))
            return torch.cat(out)

        def probe(model):
            ftr, fte = feats(model, rtr, dtr), feats(model, rte, dte)
            mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
            lin = nn.Linear(ftr.shape[1], NC).to(dev)
            o = torch.optim.Adam(lin.parameters(), 1e-2, weight_decay=1e-4)
            for _ in range(300):
                l_ = F.binary_cross_entropy_with_logits(lin((ftr - mu) / sd), ytr)
                o.zero_grad()
                l_.backward()
                o.step()
            with torch.no_grad():
                return ap_macro(torch.sigmoid(lin((fte - mu) / sd)).cpu().numpy(), yte.cpu().numpy())
        net.eval()
        val, ref = probe(net), probe(ref_net.eval())
        metric = "linear-probe test mAP (RGB-D tokens)"
    conv = loss_decreased(run)
    ok = conv and val > ref
    reason = "converged, above the reference" if ok else ("no loss decrease" if not conv else "not above the reference")
    finish(run, "pass" if ok else "fail", reason, metric, val, ref, notes)


if __name__ == "__main__":
    main()

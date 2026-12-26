"""Whole training set in memory (GPU by default), batches cut by index.

Same sampling as data_loaders.AudioDataset: a random 2 s window per clip, the
shifted copy with probability 1/2, ContentVec stretched to mel frames with
'nearest'. ContentVec stays at its own 50 fps, so 68 h take about 34 GB.
"""
from pathlib import Path

import numpy as np
import torch

from ht1.common import HOP, SR

KEYS = {"units": torch.float16, "mel": torch.float16, "aug_mel": torch.float16,
        "f0": torch.float32, "volume": torch.float32, "aug_vol": torch.float32}


class Features:
    def __init__(self, roots, rows, spk, device="cuda", verbose=True):
        files = {p.stem: p for r in roots for p in Path(r).rglob("*.npz")}
        need = sorted({r["singer"] for r in rows})
        lost = [s for s in need if s not in files]
        if lost:
            raise SystemExit(f"no features for {lost}. Attach every feature part.")
        self.spk, self.device, role = spk, device, {r["clip_id"]: r["role"] for r in rows}
        info, sizes = {}, {"n_frames": 0, "n_units": 0}
        for s in need:
            with np.load(files[s]) as z:
                info[s] = {k: z[k] for k in ("clip_id", "n_frames", "n_units", "keyshift")}
            for k in sizes:
                sizes[k] += int(info[s][k].sum())
        have = {c for s in need for c in info[s]["clip_id"]}
        self.missing = sorted(set(role) - have)
        dims = {"units": (sizes["n_units"], 768), "mel": (sizes["n_frames"], 80), "aug_mel": (sizes["n_frames"], 80)}
        self.x = {k: torch.empty(dims.get(k, (sizes["n_frames"],)), dtype=t, device=device) for k, t in KEYS.items()}
        fpos = upos = 0
        cols = {k: [] for k in ("id", "role", "spk", "frame", "n_frames", "unit", "n_units", "key")}
        for i, s in enumerate(need):
            z = info[s]
            with np.load(files[s]) as f:
                for k in KEYS:
                    a = torch.from_numpy(f[k])
                    at = upos if k == "units" else fpos
                    self.x[k][at:at + len(a)] = a.to(device)
            cols["id"] += list(z["clip_id"])
            cols["role"] += [role.get(c, "") for c in z["clip_id"]]
            cols["spk"] += [spk[s]] * len(z["clip_id"])
            cols["frame"].append(fpos + np.cumsum(z["n_frames"]) - z["n_frames"])
            cols["unit"].append(upos + np.cumsum(z["n_units"]) - z["n_units"])
            for k in ("n_frames", "n_units"):
                cols[k].append(z[k])
            cols["key"].append(z["keyshift"])
            fpos += int(z["n_frames"].sum())
            upos += int(z["n_units"].sum())
            if verbose and (i + 1) % 10 == 0:
                print(f"  loaded {i + 1}/{len(need)} singers", flush=True)
        self.id, self.role = np.array(cols["id"]), np.array(cols["role"])
        t = lambda k, d: torch.as_tensor(np.concatenate(cols[k]) if isinstance(cols[k][0], np.ndarray) else cols[k], dtype=d, device=device)
        self.frame, self.n_frames = t("frame", torch.int64), t("n_frames", torch.int64)
        self.unit, self.n_units = t("unit", torch.int64), t("n_units", torch.int64)
        self.key, self.sid = t("key", torch.float32), t("spk", torch.int64)
        self.gb = sum(v.numel() * v.element_size() for v in self.x.values()) / 1e9

    def clips(self, role):
        return torch.as_tensor(np.flatnonzero(self.role == role), device=self.device)

    def cut(self, clip, start, length, aug):
        """clip, start: [B] ints; aug: [B] bools -> dict of batched tensors (float32)."""
        step = torch.arange(length, device=self.device)[None]
        local = start[:, None] + step
        f = self.frame[clip][:, None] + local
        # F.interpolate(mode='nearest') picks floor(i * n_units / n_frames)
        u = self.unit[clip][:, None] + local * self.n_units[clip][:, None] // self.n_frames[clip][:, None]
        a, key = aug[:, None], torch.where(aug, self.key[clip], torch.zeros_like(self.key[clip]))
        pick = lambda k0, k1, m: torch.where(m, self.x[k1][f], self.x[k0][f]).float()
        return dict(units=self.x["units"][u].float(), mel=pick("mel", "aug_mel", a[..., None]),
                    volume=pick("volume", "aug_vol", a)[..., None],
                    f0=(self.x["f0"][f] * 2 ** (key[:, None] / 12))[..., None],
                    spk_id=self.sid[clip][:, None], aug_shift=key[:, None, None])

    def batches(self, role, batch, seconds, seed, step=0):
        """Endless shuffled batches. `step` continues the same order after a resume."""
        pool = self.clips(role)
        n_batch = len(pool) // batch
        length = int(seconds * SR / HOP)
        while True:
            epoch, k0 = divmod(step, n_batch)
            g = torch.Generator(self.device).manual_seed(seed * 100003 + epoch)
            order = pool[torch.randperm(len(pool), generator=g, device=self.device)]
            for k in range(n_batch):
                r = torch.rand(2, batch, generator=g, device=self.device)   # drawn before skipping: same stream
                if k < k0:
                    continue
                clip = order[k * batch:(k + 1) * batch]
                room = self.n_frames[clip] * HOP / SR - seconds - 0.1
                start = (r[0] * room * SR / HOP).long().clamp_(min=0)
                yield self.cut(clip, start, length, r[1] < 0.5)
                step += 1

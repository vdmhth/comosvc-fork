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
    """x: one long tensor per feature; the other arguments have one entry per clip, in order."""

    def __init__(self, x, clip_id, n_frames, n_units, keyshift, rows, spk, device):
        info = {r["clip_id"]: r for r in rows}
        t = lambda a, d: torch.as_tensor(np.asarray(a), dtype=d, device=device)
        n_frames, n_units = np.asarray(n_frames, np.int64), np.asarray(n_units, np.int64)
        self.x, self.spk, self.device = x, spk, device
        self.id = np.array([str(c) for c in clip_id])
        self.role = np.array([info[c]["role"] if c in info else "" for c in self.id])
        self.missing = sorted(set(info) - set(self.id))
        self.frame, self.n_frames = t(np.cumsum(n_frames) - n_frames, torch.int64), t(n_frames, torch.int64)
        self.unit, self.n_units = t(np.cumsum(n_units) - n_units, torch.int64), t(n_units, torch.int64)
        self.key = t(keyshift, torch.float32)
        # a clip outside the list is never drawn, so its speaker id does not matter
        self.sid = t([spk[info[c]["singer"]] if c in info else 0 for c in self.id], torch.int64)
        assert all(len(v) == (n_units if k == "units" else n_frames).sum() for k, v in x.items())
        self.gb = sum(v.numel() * v.element_size() for v in x.values()) / 1e9

    @classmethod
    def from_files(cls, roots, rows, spk, device="cuda", verbose=True):
        """Read the .npz files of extract.py."""
        files = {p.stem: p for r in roots for p in Path(r).rglob("*.npz")}
        need = sorted({r["singer"] for r in rows})
        lost = [s for s in need if s not in files]
        if lost:
            raise SystemExit(f"no features for {lost}. Attach every feature part.")
        cols = {k: [] for k in ("clip_id", "n_frames", "n_units", "keyshift")}
        for s in need:
            with np.load(files[s]) as z:
                for k in cols:
                    cols[k].append(z[k])
        cols = {k: np.concatenate(v) for k, v in cols.items()}
        F, U = int(cols["n_frames"].sum()), int(cols["n_units"].sum())
        dims = {"units": (U, 768), "mel": (F, 80), "aug_mel": (F, 80)}
        x = {k: torch.empty(dims.get(k, (F,)), dtype=t, device=device) for k, t in KEYS.items()}
        at = dict.fromkeys(KEYS, 0)
        for i, s in enumerate(need):
            with np.load(files[s]) as z:
                for k in KEYS:
                    a = torch.from_numpy(z[k])
                    x[k][at[k]:at[k] + len(a)] = a.to(device)
                    at[k] += len(a)
            if verbose and (i + 1) % 10 == 0:
                print(f"  loaded {i + 1}/{len(need)} singers", flush=True)
        return cls(x, rows=rows, spk=spk, device=device, **cols)

    @classmethod
    def from_audio(cls, roots, rows, spk, assets, device="cuda", workers=None, seed=1806):
        """Compute everything now: CPU processes read, resample and run DIO while the GPU does ContentVec and mel.

        Same functions and same random shifts as extract.py, so the result is the same as from_files.
        """
        import multiprocessing as mp
        import os
        import threading
        import time

        import utils
        from Vocoder import Vocoder
        from ht1.common import find_wavs
        from ht1.contentvec import ContentVec
        from ht1.extract import _init, _job, gpu_features, shift_of
        t0, workers = time.time(), workers or os.cpu_count()
        rows = sorted(rows, key=lambda r: (r["singer"], r["clip_id"]))
        wavs = find_wavs(roots)
        lost = [r["clip_id"] for r in rows if r["clip_id"] not in wavs]
        if lost:
            raise SystemExit(f"{len(lost)} clips have no audio, e.g. {lost[:5]}. Attach both parts of the separated audio.")
        room = threading.BoundedSemaphore(workers * 8)      # clips waiting for the GPU, so RAM stays small

        def jobs():
            for r in rows:
                room.acquire()
                yield r["clip_id"], wavs[r["clip_id"]]

        pool = mp.get_context("spawn").Pool(workers, initializer=_init)
        cv = ContentVec(Path(assets) / "contentvec_hubert.pt", device)
        voc = Vocoder("m4-gan", str(Path(assets) / "m4singer_hifigan/model_ckpt_steps_1970000.ckpt"), device=device)
        volume_of = utils.Volume_Extractor(HOP).extract
        parts, buf = {k: [] for k in KEYS}, {k: [] for k in KEYS}
        cols, bad, sec, shown = [], [], 0.0, time.time()

        def flush():
            for k in KEYS:
                if buf[k]:
                    parts[k].append(torch.cat(buf[k]))
                    buf[k].clear()

        for i, (cid, res, err) in enumerate(pool.imap(_job, jobs(), chunksize=1)):
            room.release()
            if err is None and abs(len(res[0]) / SR - rows[i]["duration"]) > 0.05:
                err = f"length {len(res[0]) / SR:.2f}s, list says {rows[i]['duration']:.2f}s"
            if err:
                bad.append((cid, err))
                continue
            wav, wav16, f0, _ = res
            vs, ks = shift_of(cid, float(np.abs(wav).max()), seed)
            f = gpu_features(wav, wav16, f0, vs, ks, cv, voc.extract, volume_of, device, to_numpy=False)
            for k in KEYS:
                buf[k].append(f[k])
            cols.append((cid, len(f0), len(f["units"]), ks))
            sec += len(wav) / SR
            if len(buf["f0"]) == 512:
                flush()
            if time.time() - shown > 30 or i + 1 == len(rows):
                shown = time.time()
                el = shown - t0
                print(f"  features {i + 1}/{len(rows)} clips | {el / 60:.1f} min | {sec / el:.0f}x real time | "
                      f"left {(len(rows) - i - 1) * el / (i + 1) / 60:.1f} min", flush=True)
        pool.close()
        flush()
        del cv, voc
        x = {k: torch.cat(parts.pop(k)) for k in list(KEYS)}    # one feature at a time: peak = total + the largest one
        for k, v in x.items():
            assert all(torch.isfinite(c).all() for c in v.split(1 << 22)), f"non-finite values in {k}"
        if device != "cpu":
            torch.cuda.empty_cache()
        for c in bad[:20]:
            print("  SKIPPED", *c, flush=True)
        return cls(x, *zip(*cols), rows=rows, spk=spk, device=device)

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

"""Extract CoMoSVC features from 48 kHz lead vocals, straight to compact files.

Same signal path as preprocessing1_resample.py + preprocessing3_feature.py:
    48 kHz -> 24 kHz -> peak 0.95 -> F0 (DIO), volume, mel, pitch/volume-shifted mel
                                  -> 16 kHz -> ContentVec layer 12
Differences: no .spec.pt (the loader never reads it), no 24 kHz wavs on disk,
mel and ContentVec stored as float16 (the old runs cached them as fp16 as well),
and the random shift of a clip depends only on its id, so a rerun gives the same files.

    python ht1/extract.py --audio /kaggle/input/... --clips ht1_clips.csv \
        --assets /kaggle/input/.../como_assets --out /kaggle/working/features --part 1

Output: <out>/<Singer>.npz per singer. Singers already present in --out or --done are skipped.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ht1.common import HOP, SR, SR_CV, balanced_parts, find_wavs, read_clips, sha256


def load_clip(path):
    """CPU part of one clip: wav 24 kHz (peak 0.95), wav 16 kHz, F0."""
    import librosa
    import soundfile as sf
    from Features import DioF0Predictor
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    wav = wav / (0.00001 + np.abs(wav).max()) * 0.95
    wav16 = librosa.resample(wav, orig_sr=SR, target_sr=SR_CV)
    f0, uv = DioF0Predictor(hop_length=HOP, sampling_rate=SR).compute_f0_uv(wav)
    return wav.astype(np.float32), wav16.astype(np.float32), np.asarray(f0, np.float32), float(np.mean(uv))


def _job(item):
    cid, path = item
    try:
        return cid, load_clip(path), None
    except Exception as e:   # report the clip, do not lose the whole run
        return cid, None, f"{type(e).__name__}: {e}"


def _init():
    import torch
    torch.set_num_threads(1)


def shift_of(cid, peak, seed):
    """The authors' random volume and key shift, seeded by clip id."""
    rng = random.Random(f"{seed}-{cid}")
    max_shift = min(1, math.log10(1 / (peak + 1e-5)))
    return rng.uniform(-1, max_shift), rng.uniform(-5, 5)


def gpu_features(wav, wav16, f0, vol_shift, keyshift, cv, mel_of, volume_of, device, to_numpy=True):
    import torch
    import mel_processing
    audio = torch.from_numpy(wav)[None]
    on_dev = audio.to(device)
    gain = 10 ** vol_shift
    units = cv.encoder(torch.from_numpy(wav16).to(device))[0].T
    mel = mel_of(on_dev, SR)[0]
    aug = mel_of(on_dev * gain, SR, keyshift=keyshift)[0]
    mel_processing.hann_window.clear()   # one window per random key shift would pile up
    out = dict(units=units.half(), mel=mel.half(), aug_mel=aug.half(),
               volume=volume_of(on_dev), aug_vol=volume_of(on_dev * gain))
    if to_numpy:
        out = {k: v.cpu().numpy() for k, v in out.items()}
    out["f0"] = f0 if to_numpy else torch.from_numpy(f0).to(device)
    n = len(f0)
    assert all(len(out[k]) == n for k in ("mel", "aug_mel", "volume", "aug_vol")), {k: v.shape for k, v in out.items()}
    if to_numpy:
        assert all(np.isfinite(v).all() for v in out.values()), "non-finite feature"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", nargs="+", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--done", nargs="*", default=[], help="outputs of earlier runs")
    ap.add_argument("--part", type=int, default=1)
    ap.add_argument("--parts", type=int, default=2)
    ap.add_argument("--singers", nargs="*", help="only these singers (for a quick test)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--hours", type=float, default=11.0)
    ap.add_argument("--seed", type=int, default=1806)
    args = ap.parse_args()

    import torch
    import utils
    from Vocoder import Vocoder
    from ht1.contentvec import ContentVec

    start = time.time()
    rows = read_clips(args.clips)
    singers = args.singers or balanced_parts(rows, args.parts)[args.part - 1]
    rows = [r for r in rows if r["singer"] in set(singers)]
    wavs = find_wavs(args.audio)
    missing = [r["clip_id"] for r in rows if r["clip_id"] not in wavs]
    if missing:
        sys.exit(f"{len(missing)} of {len(rows)} clips have no audio, e.g. {missing[:5]}. "
                 "Attach every part of the separated audio.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    done = {p.stem for d in [out, *args.done] for p in Path(d).rglob("*.npz")}
    todo = [s for s in singers if s not in done]
    need = sum(r["duration"] for r in rows if r["singer"] in todo) * 0.14e6
    free = shutil.disk_usage(out).free
    print(f"part {args.part}/{args.parts}: {len(todo)}/{len(singers)} singers to do, "
          f"about {need/1e9:.1f} GB to write, {free/1e9:.1f} GB free", flush=True)
    if need > free:
        sys.exit("Not enough disk. Raise --parts.")

    pool = mp.get_context("spawn").Pool(args.workers, initializer=_init)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cv = ContentVec(Path(args.assets) / "contentvec_hubert.pt", device)
    voc = Vocoder("m4-gan", str(Path(args.assets) / "m4singer_hifigan/model_ckpt_steps_1970000.ckpt"), device=device)
    assert (voc.vocoder_sample_rate, voc.vocoder_hop_size, voc.dimension) == (SR, HOP, 80)
    volume_of = utils.Volume_Extractor(HOP).extract
    audio_done, bad, quiet = 0.0, [], []
    for i, s in enumerate(todo):
        if time.time() - start > args.hours * 3600:
            print("Time is up. Attach this output with --done and run again.", flush=True)
            break
        clips = sorted((r for r in rows if r["singer"] == s), key=lambda r: r["clip_id"])
        dur = {r["clip_id"]: r["duration"] for r in clips}
        keep, meta = {}, []
        for cid, res, err in pool.imap(_job, [(c, wavs[c]) for c in dur], chunksize=2):
            if err is None and abs(len(res[0]) / SR - dur[cid]) > 0.05:
                err = f"length {len(res[0]) / SR:.2f}s, manifest says {dur[cid]:.2f}s"
            if err is None:
                wav, wav16, f0, voiced = res
                vs, ks = shift_of(cid, float(np.abs(wav).max()), args.seed)
                try:
                    x = gpu_features(wav, wav16, f0, vs, ks, cv, voc.extract, volume_of, device)
                except AssertionError as e:
                    err = str(e)
            if err:
                bad.append((cid, err))
                print(f"  SKIPPED {cid}: {err}", flush=True)
                continue
            for k, v in x.items():
                keep.setdefault(k, []).append(v)
            if voiced < 0.05:    # kept: leaving clips out is decided at training time, for all models alike
                quiet.append(cid)
                print(f"  note: {cid} has almost no voiced frame", flush=True)
            meta.append((cid, len(f0), len(x["units"]), ks, vs, voiced))
            audio_done += dur[cid]
        pack = {k: np.concatenate(v) for k, v in keep.items()}
        cols = list(zip(*meta))
        pack.update(clip_id=np.array(cols[0]), n_frames=np.array(cols[1]), n_units=np.array(cols[2]),
                    keyshift=np.array(cols[3], np.float32), vol_shift=np.array(cols[4], np.float32),
                    voiced=np.array(cols[5], np.float32))
        tmp = out / f"{s}.tmp"
        with open(tmp, "wb") as f:
            np.savez(f, **pack)
        os.replace(tmp, out / f"{s}.npz")     # a killed run never leaves a half file
        el = time.time() - start
        print(f"[{i+1}/{len(todo)}] {s}: {len(meta)} clips | {audio_done/3600:.2f} h audio "
              f"in {el/60:.1f} min ({audio_done/el:.0f}x)", flush=True)
    pool.close()
    have = {p.stem for d in [out, *args.done] for p in Path(d).rglob("*.npz")}
    left = [s for s in singers if s not in have]
    report = dict(part=args.part, parts=args.parts, singers=singers, left=left, skipped=bad, almost_unvoiced=quiet, clips_sha256=sha256(args.clips), seed=args.seed)
    (out / f"report_part{args.part}.json").write_text(json.dumps(report, indent=1))
    print(f"left: {left or 'none'} | skipped clips: {len(bad)}", flush=True)


if __name__ == "__main__":
    main()

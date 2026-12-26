"""Tiny stand-ins (random weights, synthetic singing) so the pipeline runs on a CPU without downloads."""
import csv
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml

HIFIGAN = dict(audio_num_mel_bins=80, audio_sample_rate=24000, fft_size=512, hop_size=128, win_size=512, fmin=30, fmax=12000,
               resblock="1", resblock_kernel_sizes=[3], resblock_dilation_sizes=[[1, 3, 5]], upsample_rates=[8, 4, 2, 2],
               upsample_kernel_sizes=[16, 8, 4, 4], upsample_initial_channel=32, use_pitch_embed=True)


def sing(path, seconds, hz, seed):
    """Vowel-like harmonics with vibrato, pauses and noise at 48 kHz."""
    r, sr = np.random.default_rng(seed), 48000
    t = np.arange(int(seconds * sr)) / sr
    f = hz * 2 ** (np.sin(2 * np.pi * 5.5 * t) * 0.3 / 12 + np.repeat(r.integers(-4, 5, 40), len(t) // 40 + 1)[:len(t)] / 12)
    ph = 2 * np.pi * np.cumsum(f) / sr
    x = sum(np.sin(k * ph) / k for k in range(1, 20)) * (np.sin(2 * np.pi * 0.4 * t) > -0.7)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, 0.2 * x / np.abs(x).max() + 0.001 * r.standard_normal(len(t)), sr, subtype="PCM_16")


def assets(root):
    from ht1.contentvec import _canonical, _model
    from pitch_extractor import PitchExtractor
    from utils import DotDict
    from vocoder.m4gan.hifigan import HifiGanGenerator
    torch.manual_seed(0)
    root = Path(root)
    for d in ("m4singer_hifigan", "m4singer_pe"):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / "m4singer_hifigan/config.yaml").write_text(yaml.safe_dump(HIFIGAN))
    torch.save({"state_dict": {"model_gen": HifiGanGenerator(DotDict(HIFIGAN)).state_dict()}}, root / "m4singer_hifigan/model_ckpt_steps_1970000.ckpt")
    torch.save({"state_dict": {f"model.{k}": v for k, v in PitchExtractor().state_dict().items()}}, root / "m4singer_pe/model_ckpt_steps_280000.ckpt")
    torch.save({_canonical(k): v.clone() for k, v in _model().state_dict().items()}, root / "contentvec_hubert.pt")


def corpus(root, singers=(("Al-One", 130), ("Bea-Two", 260), ("Cy-Three", 180)), n=6):
    root, rows = Path(root), []
    for i, (s, hz) in enumerate(singers):
        for k in range(1, n + 1):
            cid, sec = f"{i + 1:04d}{k:04d}", 5 + 0.37 * k
            sing(root / f"part{i % 2}" / s / f"{s}_{cid}.wav", sec, hz, i * 100 + k)
            rows.append([cid, s, "val" if k == 1 and i < 2 else "train", round(sec, 3)])
    with open(root / "ht1_clips.csv", "w", newline="") as f:
        csv.writer(f).writerows([["clip_id", "singer", "role", "duration"], *rows])
    return root / "ht1_clips.csv"

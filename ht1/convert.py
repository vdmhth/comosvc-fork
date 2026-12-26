"""Convert wavs with a trained checkpoint (System 1, Track A: seen targets).

    python ht1/convert.py --ckpt logs/como/model_200000.pt --assets A --pairs pairs.csv --out converted

pairs.csv: wav,target,key,out  (target = training singer, key = semitones, out = file name)
config.yaml must sit next to the checkpoint, or pass --config.
Default sampling: 50 steps for a teacher, 1 step for a student; change with --sampling-steps.
Sources go through the same 24 kHz / peak 0.95 / DIO / ContentVec path as the training data.
"""
import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import utils
from ht1.common import HOP, SR


class Converter:
    def __init__(self, ckpt, assets, config=None, sampling_steps=None, device="cuda"):
        from Vocoder import Vocoder
        from ht1.contentvec import ContentVec
        from ht1.train import build
        cfg = utils.load_config(config or Path(ckpt).parent / "config.yaml")
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)["model"]
        self.teacher = not any(k.startswith("decoder.denoise_fn_ema.") for k in sd)
        self.model = build(cfg, self.teacher)
        self.model.load_state_dict(sd)
        self.model.to(device).eval()
        if sampling_steps:
            self.model.decoder.total_steps = sampling_steps
        self.spk, self.device = cfg["spk"], device
        self.cv = ContentVec(Path(assets) / "contentvec_hubert.pt", device)
        self.voc = Vocoder("m4-gan", str(Path(assets) / "m4singer_hifigan/model_ckpt_steps_1970000.ckpt"), device=device)
        self.volume = utils.Volume_Extractor(HOP).extract

    @torch.no_grad()
    def __call__(self, wav_path, target, key=0, seed=1234):
        from ht1.extract import load_clip
        wav, wav16, f0, _ = load_clip(wav_path)
        t = lambda a: torch.from_numpy(a).to(self.device)
        units = utils.repeat_expand_2d(self.cv.encoder(t(wav16))[0], len(f0), "nearest").T[None].float()
        f0 = (t(f0) * 2 ** (key / 12))[None, :, None]
        vol = self.volume(t(wav)[None])[None, :, None]
        torch.manual_seed(seed)
        mel = self.model(units, f0, vol, torch.tensor([[self.spk[target]]], device=self.device), infer=True)
        return self.voc.infer(mel, f0).squeeze().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config")
    ap.add_argument("--assets", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sampling-steps", type=int)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    import soundfile as sf
    conv = Converter(args.ckpt, args.assets, args.config, args.sampling_steps, args.device)
    with open(args.pairs, encoding="utf-8") as f:
        pairs = list(csv.DictReader(f))
    unknown = sorted({p["target"] for p in pairs} - set(conv.spk))
    if unknown:
        sys.exit(f"not training singers: {unknown}")
    for i, p in enumerate(pairs):
        dst = Path(args.out) / p["out"]
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(dst, conv(p["wav"], p["target"], float(p.get("key") or 0)), SR)
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{len(pairs)}", flush=True)


if __name__ == "__main__":
    main()

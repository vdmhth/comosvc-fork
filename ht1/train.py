"""Train the CoMoSVC teacher, then distil the one-step CoMoSVC student.

Model, losses, optimiser and LR schedule are the authors' (ComoSVC.py, como.py, train.py):
AdamW, weight decay 0, LR halved every 100k steps, batch 48, 2 s crops,
teacher LR 1e-4, student LR 5e-5 with loss x1000.
What is new: data on the GPU, a fixed validation set with fixed noise, milestones, time limit, resume.

    python ht1/train.py --stage teacher --features F1 F2 --clips ht1_clips.csv --assets A --out logs
    python ht1/train.py --stage como --teacher logs/teacher/model_300000.pt ...
"""
import argparse
import csv
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import utils
from ComoSVC import ComoSVC
from ht1.common import HOP, SR, make_config, read_clips, sha256, speakers
from ht1.data import Features

DEFAULT = {"teacher": dict(steps=300000, lr=1e-4, amp="bf16", key="lr"),
           "como": dict(steps=200000, lr=5e-5, amp="fp32", key="comolr")}


def link_assets(assets):
    """The authors' code opens these folders relative to the working directory."""
    for name in ("m4singer_hifigan", "m4singer_pe"):
        if not Path(name).exists():
            os.symlink(Path(assets).resolve() / name, name)


def build(cfg, teacher):
    m = cfg["model"]
    return ComoSVC(cfg["data"]["encoder_out_channels"], m["n_spk"], m["use_pitch_aug"], 80,
                   m["n_layers"], m["n_chans"], m["n_hidden"], 50 if teacher else 1, teacher=teacher)


def newest(roots, stage):
    """last.pt with the most steps for this stage, anywhere under the given folders."""
    step = lambda p: torch.load(p, map_location="cpu", weights_only=True, mmap=True)["global_step"]
    return max((p for r in roots for p in Path(r).rglob("last.pt") if p.parent.name == stage), key=step, default=None)


def same_list(ck, path, clips_sha):
    """Speaker ids and held-out songs both follow the clip list, so a checkpoint only continues its own list."""
    if ck.get("clips_sha256") != clips_sha:
        sys.exit(f"{path} was trained on another clip list (older split, or SKIP_SILENT changed). Detach it and start again.")


def save(path, step, model, clips_sha, opt=None):
    d = dict(global_step=step, clips_sha256=clips_sha, model=model.state_dict())
    if opt is not None:
        d["optimizer"] = opt.state_dict()
    torch.save(d, str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)


def loss_of(model, b, amp):
    with torch.autocast(b["mel"].device.type, dtype=torch.bfloat16, enabled=amp == "bf16"):
        return model(b["units"], b["f0"], b["volume"], b["spk_id"], aug_shift=b["aug_shift"], gt_spec=b["mel"], infer=False)


@torch.no_grad()
def validate(model, feats, clips, amp, batch=64):
    """Middle 2 s of each clip, no shift, same noise every time, so numbers are comparable."""
    model.eval()
    cuda = [torch.cuda.current_device()] if feats.device != "cpu" else []
    total, L = 0.0, int(2 * SR / HOP)
    with torch.random.fork_rng(devices=cuda):
        torch.manual_seed(1234)
        for c in clips.split(batch):
            b = feats.cut(c, (feats.n_frames[c] - L) // 2, L, torch.zeros_like(c, dtype=torch.bool))
            total += loss_of(model, b, amp).item() * len(c)
    model.train()
    return total / len(clips)


@torch.no_grad()
def samples(model, feats, vocoder, out, sampling_steps):
    """Two held-out clips (lowest and highest voice), each to its own singer and to the other one."""
    import soundfile as sf
    model.eval()
    names = {i: s for s, i in feats.spk.items()}
    val = feats.clips("val")
    first = {int(i): int(val[feats.sid[val] == i][0]) for i in feats.sid[val].unique()}
    med = {i: float(feats.x["f0"][feats.frame[c]:feats.frame[c] + feats.n_frames[c]].median()) for i, c in first.items()}
    low, high = min(med, key=med.get), max(med, key=med.get)
    pairs = dict.fromkeys([(low, low), (low, high), (high, high), (high, low)])
    out.mkdir(parents=True, exist_ok=True)
    cuda = [torch.cuda.current_device()] if feats.device != "cpu" else []
    model.decoder.total_steps = sampling_steps
    with torch.random.fork_rng(devices=cuda):
        for a, b in pairs:
            torch.manual_seed(1234)
            c = torch.tensor([first[a]], device=val.device)
            x = feats.cut(c, torch.zeros_like(c), int(feats.n_frames[c]), torch.zeros_like(c, dtype=torch.bool))
            shift = round(12 * math.log2(med[b] / med[a])) if med[a] > 0 and med[b] > 0 else 0
            f0 = x["f0"] * 2 ** (shift / 12)
            mel = model(x["units"], f0, x["volume"], torch.full_like(x["spk_id"], b), infer=True)
            wav = vocoder.infer(mel.float(), f0).squeeze().float().cpu().numpy()
            sf.write(out / f"{feats.id[int(c)]}_{names[a]}_to_{names[b]}_key{shift:+d}.wav", wav, SR)
    model.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=DEFAULT, required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--audio", nargs="+", help="separated 48 kHz vocals: features are computed at the start of the session")
    src.add_argument("--features", nargs="+", help="output of extract.py")
    ap.add_argument("--workers", type=int, help="CPU processes for --audio, default all cores")
    ap.add_argument("--clips", required=True)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--out", default="logs")
    ap.add_argument("--teacher", help="teacher checkpoint, for --stage como")
    ap.add_argument("--resume", nargs="*", default=[], help="outputs of earlier sessions")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--amp", choices=["bf16", "fp32"])
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--hours", type=float, default=11.0)
    ap.add_argument("--val-every", type=int, default=5000)
    ap.add_argument("--keep-every", type=int, default=50000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1806)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    begin, teacher = time.time(), args.stage == "teacher"
    for k in ("steps", "lr", "amp"):
        if getattr(args, k) is None:
            setattr(args, k, DEFAULT[args.stage][k])
    out = Path(args.out) / args.stage
    out.mkdir(parents=True, exist_ok=True)
    link_assets(args.assets)
    if args.device != "cpu":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

    rows = read_clips(args.clips)
    spk = speakers(rows)
    clips_sha = sha256(args.clips)
    cfg = make_config(spk, batch_size=args.batch, amp_dtype=args.amp, max_steps=args.steps, **{DEFAULT[args.stage]["key"]: args.lr})
    utils.save_config(out / "config.yaml", json.loads(json.dumps(cfg)))
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    # refuse a wrong checkpoint before spending GPU time on features
    last = newest([out, *args.resume], args.stage)
    if not teacher and not args.teacher:
        sys.exit("--stage como needs --teacher")
    for p in filter(None, (last, None if teacher else args.teacher)):
        same_list(torch.load(p, map_location="cpu", weights_only=True, mmap=True), p, clips_sha)
    if args.audio:
        feats = Features.from_audio(args.audio, rows, spk, args.assets, args.device, args.workers)
    else:
        feats = Features.from_files(args.features, rows, spk, args.device)
    print(f"{len(feats.clips('train'))} train + {len(feats.clips('val'))} val clips, {len(spk)} singers, "
          f"{feats.gb:.1f} GB on {args.device}, {time.time() - begin:.0f}s", flush=True)
    if feats.missing:
        print(f"WARNING: {len(feats.missing)} clips of the list have no features: {feats.missing[:10]}", flush=True)
        if len(feats.missing) > 0.005 * len(rows):
            sys.exit("Too many clips are missing.")

    torch.manual_seed(args.seed)      # after the features: same start whichever way they were loaded
    model = build(cfg, teacher)
    if not teacher:
        utils.load_teacher_model_with_pitch(model, args.teacher)
    model.to(args.device).train()
    # as in the authors' train.py, distillation only updates the denoiser
    params = list(model.parameters() if teacher else model.decoder.denoise_fn.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0, fused=args.device != "cpu")
    step = 0
    if last:
        ck = torch.load(last, map_location=args.device, weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step = ck["global_step"]
        del ck
        if last.parent.resolve() != out.resolve():      # bring the history along
            for f in [*last.parent.glob("log.csv"), *last.parent.glob("model_*.pt")]:
                shutil.copy2(f, out / f.name)
        print(f"resumed from {last}, step {step}", flush=True)
    vocoder = None
    val = feats.clips("val")
    tr = feats.clips("train")
    probe = tr[torch.linspace(0, len(tr) - 1, min(len(val), len(tr)), device=tr.device).long()]
    log = out / "log.csv"
    if not log.exists():
        log.write_text("step,lr,loss,val,train_probe,steps_per_s\n")
    run, seen, t0, s0, stop = 0.0, 0, time.time(), step, False
    first = step
    data = feats.batches("train", args.batch, 2, args.seed, step)
    while step < args.steps and not stop:
        lr = args.lr * 0.5 ** (step // 100000)
        for g in opt.param_groups:
            g["lr"] = lr
        loss = loss_of(model, next(data), args.amp) * (1 if teacher else 1000)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        run = run + loss.detach()
        seen += 1
        if step % args.log_every == 0:
            if step - first == 500:
                print(f"speed {500 / (time.time() - t0):.1f} step/s, about {(args.steps - step) * (time.time() - t0) / 500 / 3600:.1f} h left", flush=True)
            stop = time.time() - begin > args.hours * 3600 - 600
            if not math.isfinite(float(run)):
                sys.exit(f"loss is not finite at step {step}; last.pt is still good")
        if step % args.val_every == 0 or step == args.steps or stop:
            v, p = validate(model, feats, val, args.amp), validate(model, feats, probe, args.amp)
            k = 1 if teacher else 1000
            sps = (step - s0) / (time.time() - t0)
            with open(log, "a") as f:
                f.write(f"{step},{lr:g},{float(run) / seen:.5f},{v * k:.5f},{p * k:.5f},{sps:.2f}\n")
            print(f"step {step}/{args.steps} | lr {lr:g} | loss {float(run) / seen:.4f} | val {v * k:.4f} | "
                  f"train probe {p * k:.4f} | {sps:.1f} step/s | left {(args.steps - step) / sps / 3600:.1f} h", flush=True)
            run, seen = 0.0, 0
            save(out / "last.pt", step, model, clips_sha, opt)
            if step % args.keep_every == 0 or step == args.steps:
                save(out / f"model_{step}.pt", step, model, clips_sha)
                if vocoder is None:
                    from Vocoder import Vocoder
                    vocoder = Vocoder("m4-gan", "m4singer_hifigan/model_ckpt_steps_1970000.ckpt", device=args.device)
                samples(model, feats, vocoder, out / f"samples_{step}", 50 if teacher else 1)
            t0, s0 = time.time(), step
    print("DONE" if step >= args.steps else f"Time is up at step {step}. Attach this output with --resume and run again.", flush=True)


if __name__ == "__main__":
    main()

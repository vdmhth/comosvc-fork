"""The compact features and the GPU loader must equal the authors' preprocessing and AudioDataset.

    python ht1/tests/test_against_original.py
"""
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ht1.tests import fake


def main():
    tmp = Path(tempfile.mkdtemp())
    os.chdir(tmp)
    fake.assets("assets")
    clips = fake.corpus("audio")
    run = lambda *a: subprocess.run([sys.executable, str(REPO / a[0]), *map(str, a[1:])], check=True)
    run("ht1/extract.py", "--audio", "audio", "--clips", clips, "--assets", "assets", "--out", "features", "--parts", 1, "--workers", 2)

    # ---- authors' path: dataset_raw -> dataset (24 kHz wav) -> per-clip files
    (tmp / "configs").mkdir()
    for n in ("m4singer_hifigan", "m4singer_pe"):
        os.symlink(tmp / "assets" / n, n)
    from ht1.common import make_config, read_clips, speakers
    import utils, json
    rows = read_clips(clips)
    spk = speakers(rows)
    cfg = json.loads(json.dumps(make_config(spk)))
    utils.save_config("configs/diffusion.yaml", cfg)
    for p in Path("audio").glob("part*/*/*.wav"):
        d = Path("dataset_raw") / p.parent.name
        d.mkdir(parents=True, exist_ok=True)
        os.symlink(p.resolve(), d / p.name)
    run("preprocessing1_resample.py", "-n", 2)
    import preprocessing3_feature as author
    from Vocoder import Vocoder
    from ht1.contentvec import ContentVec
    from ht1.extract import shift_of
    cv = ContentVec("assets/contentvec_hubert.pt", "cpu")
    voc = Vocoder("m4-gan", "m4singer_hifigan/model_ckpt_steps_1970000.ckpt", device="cpu")
    files = sorted(Path("dataset").glob("*/*.wav"))
    real_uniform = random.uniform
    for p in files:   # feed the authors' code the same random shifts
        draws = list(shift_of(p.stem[-8:], 0.95, 1806))
        author.random.uniform = lambda a, b: draws.pop(0)
        author.process_one(str(p), cv, voc, "cpu", 128, 24000, 512, 512)
    author.random.uniform = real_uniform

    # ---- compare whole clips
    from ht1.data import Features
    feats = Features.from_files(["features"], rows, spk, "cpu")
    live = Features.from_audio(["audio"], rows, spk, "assets", "cpu", workers=2)
    for k in feats.x:       # computed at the start of training = read from extract.py's files
        assert feats.x[k].shape == live.x[k].shape and torch.allclose(feats.x[k].float(), live.x[k].float(), atol=4e-3), k
    for k in ("frame", "n_frames", "unit", "n_units", "key", "sid"):
        assert torch.equal(getattr(feats, k), getattr(live, k)), k
    assert (feats.id == live.id).all() and (feats.role == live.role).all()
    print("OK live features")
    where = {c: i for i, c in enumerate(feats.id)}
    worst = {}
    for p in files:
        i = where[p.stem[-8:]]
        f, n = int(feats.frame[i]), int(feats.n_frames[i])
        u, m = int(feats.unit[i]), int(feats.n_units[i])
        got = {k: feats.x[k][f:f + n].float().numpy() for k in ("mel", "aug_mel", "f0", "volume", "aug_vol")}
        got["units"] = feats.x["units"][u:u + m].float().numpy()
        q = str(p)
        aug, key = np.load(q + ".aug_mel.npy", allow_pickle=True)
        want = dict(mel=np.load(q + ".mel.npy"), aug_mel=np.array(aug, np.float32),
                    f0=np.array(np.load(q + ".f0.npy", allow_pickle=True)[0], np.float32),
                    volume=np.load(q + ".vol.npy"), aug_vol=np.load(q + ".aug_vol.npy"),
                    units=torch.load(q + ".soft.pt")[0].T.numpy())
        assert abs(key - float(feats.key[i])) < 1e-5
        for k in want:
            assert want[k].shape == got[k].shape, (k, want[k].shape, got[k].shape)
            worst.setdefault(k, []).append(np.abs(want[k] - got[k]).mean())
    print("mean abs difference per feature:", {k: float(f"{max(v):.2g}") for k, v in worst.items()})
    limit = dict(mel=0.01, aug_mel=0.01, f0=1.0, volume=1e-4, aug_vol=1e-4, units=0.02)
    assert all(max(worst[k]) < limit[k] for k in limit), worst

    # ---- compare batches cut from the same window
    from data_loaders import AudioDataset
    Path("list.txt").write_text("\n".join(map(str, files)) + "\n")
    import data_loaders
    data_loaders.librosa.get_duration = lambda filename, sr: __import__("soundfile").info(filename).duration
    ds = AudioDataset("list.txt", 2, 128, 24000, spk, load_all_data=False, n_spk=len(spk), unit_interpolate_mode="nearest", use_aug=True)
    diff = {}
    for t in range(60):
        k = t % len(files)
        frm, aug = random.uniform(0, 2.5), bool(t % 2)
        data_loaders.random.uniform = lambda a, b: frm
        data_loaders.random.choice = lambda x: aug
        a = ds[k]
        i = torch.tensor([where[files[k].stem[-8:]]])
        b = feats.cut(i, torch.tensor([int(frm / (128 / 24000))]), 375, torch.tensor([aug]))
        for name in ("mel", "f0", "volume", "units", "spk_id", "aug_shift"):
            x, y = a[name].float(), b[name][0].float()
            assert x.shape == y.shape, (name, x.shape, y.shape)
            diff.setdefault(name, []).append(float((x - y).abs().mean()))
    print("mean abs difference per batch field:", {k: float(f"{max(v):.2g}") for k, v in diff.items()})
    assert max(diff["units"]) < 0.03 and max(diff["mel"]) < 0.02 and max(diff["spk_id"]) == 0 and max(diff["aug_shift"]) < 1e-5

    # ---- resume keeps the batch order
    a = feats.batches("train", 4, 2, 7)
    seq = [next(a)["f0"] for _ in range(9)]
    b = feats.batches("train", 4, 2, 7, step=5)
    assert all(torch.equal(x, next(b)["f0"]) for x in seq[5:])
    print("OK", tmp)


if __name__ == "__main__":
    main()

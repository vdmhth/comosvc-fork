import csv
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
# offline Kaggle: pyworld and friends live beside the assets; appended last so nothing is shadowed
sys.path += [p for p in os.environ.get("COMO_PYDEPS", "").split(os.pathsep) if p]

SR, HOP, SR_CV = 24000, 128, 16000
ID = re.compile(r"_(\d{8})\.wav$")


def read_clips(path, roles=("train", "val")):
    """ht1_clips.csv: clip_id, singer, role, duration."""
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["role"] in roles]
    for r in rows:
        r["duration"] = float(r["duration"])
    return rows


def sha256(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def speakers(rows):
    """Speaker ids are fixed by the sorted names of the training singers."""
    return {s: i for i, s in enumerate(sorted({r["singer"] for r in rows if r["role"] == "train"}))}


def balanced_parts(rows, n):
    """Split singers into n groups of about equal hours (largest first)."""
    hours = {}
    for r in rows:
        hours[r["singer"]] = hours.get(r["singer"], 0) + r["duration"] / 3600
    groups = [[0.0, []] for _ in range(n)]
    for s in sorted(hours, key=lambda s: (-hours[s], s)):
        g = min(groups, key=lambda g: g[0])
        g[0] += hours[s]
        g[1].append(s)
    return [sorted(g[1]) for g in groups]


def find_wavs(roots):
    """8-digit clip id -> path. Works with the separation output or the merged symlinks."""
    found = {}
    for root in roots:
        for d, _, files in os.walk(root, followlinks=True):
            for f in files:
                m = ID.search(f)
                if m:
                    found.setdefault(m.group(1), os.path.join(d, f))
    return found


def make_config(spk, **train):
    """The authors' template with our speakers. Saved beside every checkpoint."""
    import utils
    cfg = utils.load_config(REPO / "configs_template" / "diffusion_template.yaml")
    cfg["model"]["n_spk"] = len(spk)
    cfg["spk"] = dict(spk)
    cfg["train"].update(train)
    return cfg

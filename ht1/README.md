# System 1 (HT1) on Kaggle

| Step | Script | Notes |
|---|---|---|
| Features (optional) | `ht1/extract.py` | 48 kHz lead vocals in, one compact `.npz` per singer out (about 0.5 GB per hour of audio) |
| Teacher | `ht1/train.py --stage teacher --audio ...` (computes the features itself) or `--features ...` | batch 48, LR 1e-4 halved every 100k steps, AdamW, weight decay 0 |
| Student | `ht1/train.py --stage como --teacher ...` | distillation to 1 step, LR 5e-5 |
| Convert | `ht1/convert.py` | list of wav, target, key |
| Test | `python ht1/tests/test_against_original.py` | CPU, no downloads: features and batches equal the original preprocessing and loader |

`ht1_clips.csv` (`clip_id,singer,role,duration`) is the only list. Speaker ids are the sorted training singers.
fairseq is not needed: `ht1/contentvec.py` converts ContentVec to transformers' HuBERT.

Changes to the original files: `mel_processing.py` (STFT on current torch), `Features.py` (fairseq imported only
when used), `Vocoder.py` (vocoder loaded once instead of once per clip), `utils.py` and `ComoSVC.py` (`weights_only=False`).

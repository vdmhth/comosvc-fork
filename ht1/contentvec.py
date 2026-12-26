"""ContentVec 768 / layer 12 without fairseq.

`convert` turns the original fairseq checkpoint (checkpoint_best_legacy_500.pt)
or the Hugging Face copy (lengyue233/content-vec-best) into one small .pt that
only holds HuBERT weights. `ContentVec` runs it with transformers' HubertModel.
"""
import pickle
import re
import types

import torch

RULES = [
    (r"^post_extract_proj\.", "feature_projection.projection."),
    (r"^layer_norm\.", "feature_projection.layer_norm."),
    (r"^mask_emb$", "masked_spec_embed"),
    (r"^encoder\.pos_conv\.0\.", "encoder.pos_conv_embed.conv."),
    (r"^feature_extractor\.conv_layers\.(\d+)\.0\.", r"feature_extractor.conv_layers.\1.conv."),
    (r"^feature_extractor\.conv_layers\.(\d+)\.2\.", r"feature_extractor.conv_layers.\1.layer_norm."),
    (r"\.self_attn_layer_norm\.", ".layer_norm."),
    (r"\.self_attn\.", ".attention."),
    (r"\.fc1\.", ".feed_forward.intermediate_dense."),
    (r"\.fc2\.", ".feed_forward.output_dense."),
]
SKIP = re.compile(r"^(final_proj|label_embs_concat|target_glu|untie_final_proj)")


class _Stub:
    """Stands in for fairseq/omegaconf classes stored next to the weights."""
    def __init__(self, *a, **k): pass
    def __setstate__(self, state): pass
    def __call__(self, *a, **k): return self
    def append(self, x): pass
    def extend(self, x): pass
    def __setitem__(self, k, v): pass


class _Unpickler(pickle.Unpickler):
    """Only tensors and plain containers are real; every other class becomes a stub."""
    def find_class(self, module, name):
        if (module, name) in {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter"),
                              ("torch", "Size"), ("builtins", "set"), ("builtins", "dict"), ("builtins", "list")} \
                or (module == "torch" and name.endswith("Storage")):
            return super().find_class(module, name)
        return type(name, (_Stub,), {})


_pickle = types.SimpleNamespace(Unpickler=_Unpickler, load=lambda f, **k: _Unpickler(f, **k).load(),
                                __name__="contentvec_pickle")


def _canonical(name):
    """One name for weight norm, whatever the torch / transformers version."""
    return (name.replace("parametrizations.weight.original0", "weight_g")
                .replace("parametrizations.weight.original1", "weight_v"))


def _model():
    from transformers import HubertConfig, HubertModel
    return HubertModel(HubertConfig()).eval()   # defaults = hubert-base, as ContentVec


def _expected():
    return {_canonical(k): v.shape for k, v in _model().state_dict().items()}


def convert(src):
    """state dict with canonical HubertModel names, from a fairseq or HF checkpoint."""
    if str(src).endswith(".safetensors"):
        from safetensors.torch import load_file
        sd = load_file(str(src))
    else:
        try:
            sd = torch.load(src, map_location="cpu", weights_only=True)
        except pickle.UnpicklingError:      # fairseq objects next to the weights
            sd = torch.load(src, map_location="cpu", weights_only=False, pickle_module=_pickle)
        sd = sd.get("model", sd)
    out = {}
    for k, v in sd.items():
        k = re.sub(r"^hubert\.", "", _canonical(k))
        if SKIP.match(k):
            continue
        for a, b in RULES:
            k = re.sub(a, b, k)
        out[k] = v.float().clone()
    want = _expected()
    # the mask embedding is only used in pre-training and may be missing
    if "masked_spec_embed" in want:
        out.setdefault("masked_spec_embed", torch.zeros(want["masked_spec_embed"]))
    missing, extra = set(want) - set(out), set(out) - set(want)
    assert not missing and not extra, f"missing {sorted(missing)[:5]}, unexpected {sorted(extra)[:5]}"
    assert all(out[k].shape == want[k] for k in want)
    return out


class ContentVec:
    """encoder(wav16k [T]) -> [1, 768, frames], same contract as Features.ContentVec768L12."""
    hidden_dim = 768

    def __init__(self, path, device="cuda"):
        sd = torch.load(path, map_location="cpu", weights_only=True)
        self.model = _model()
        own = {_canonical(k): k for k in self.model.state_dict()}
        self.model.load_state_dict({own[k]: v for k, v in sd.items()}, strict=True)
        self.model.to(device).float()

    @torch.inference_mode()
    def encoder(self, wav):
        return self.model(wav.view(1, -1).float()).last_hidden_state.transpose(1, 2)

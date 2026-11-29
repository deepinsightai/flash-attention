"""Extract real attention inputs (Q, K, V) from GPT-2 small, as a second kind of dataset for the accuracy study.

# AI-assisted: whole script.

Why: the course asks for more than one dataset. Timing does not depend on the values in Q, K and V,
but the accuracy of Performer and Linformer does. Random N(0, 1) inputs are a worst case for both, so
we also measure error on activations from a trained model reading real text.

What it does: runs GPT-2 small (124M, 12 layers, 12 heads, head dim 64, context 1024) on one
1024-token passage of WikiText-103 (test split), hooks the attention input projection of chosen layers,
splits it into Q, K, V, and saves them in bfloat16 as data/real_qkv_gpt2.pt (about 14 MB for 3 layers).
GPT-2 limits the context to 1024 tokens, so the real-data arm covers N = 512 and 1024 only.

    pip install transformers datasets      # CPU torch is enough
    python -m scripts.extract_real_qkv --out data/real_qkv_gpt2.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layers", type=int, nargs="+", default=[0, 5, 11])
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--out", default="data/real_qkv_gpt2.pt")
    a = p.parse_args(argv)

    from datasets import load_dataset
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    text = "\n".join(t for t in ds["text"][:4000] if t.strip())
    ids = tok(text, return_tensors="pt").input_ids[:, : a.n]
    assert ids.shape[1] == a.n, f"passage has only {ids.shape[1]} tokens"

    captured: dict[int, torch.Tensor] = {}
    hooks = []
    for li in a.layers:
        def hook(_m, _inp, out, li=li):
            captured[li] = out.detach()  # [1, N, 3 * 768] = q | k | v

        hooks.append(model.transformer.h[li].attn.c_attn.register_forward_hook(hook))
    with torch.no_grad():
        model(ids)
    for h in hooks:
        h.remove()

    n_heads = model.config.n_head
    layers = []
    for li in a.layers:
        q, k, v = captured[li][0].split(model.config.n_embd, dim=-1)  # each [N, 768]
        layers.append(torch.stack([x.view(a.n, n_heads, -1).transpose(0, 1) for x in (q, k, v)]))  # [3, H, N, d]
    blob = {"name": "gpt2", "layers": a.layers, "qkv": torch.stack(layers).to(torch.bfloat16),
            "source": "gpt2 (124M), wikitext-103-raw-v1 test split, first 4000 lines, first %d tokens" % a.n}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, out)
    print(f"wrote {out}: qkv {tuple(blob['qkv'].shape)} ({out.stat().st_size / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()

"""01 - Encode every sentence with COSMOS (+ BERT states), once as written and once with
the homograph's char_span replaced by [MASK].

Outputs (results/):
  latents.npy            (N, 16, 768) float16   COSMOS latents, standardized by the wrapper
  bert_token.npy         (N, 768)     float32   BERT at the homograph (mean over its word pieces)
  bert_mean.npy          (N, 768)     float32   mean of BERT over real tokens (no CLS/SEP/PAD)
  latents_ablated.npy    (N, 16, 768) float16   same, homograph -> [MASK]
  bert_mean_ablated.npy  (N, 768)     float32
  meta.csv               one row per kept sentence, in array order, with all fields
  excluded_rows.csv      rows dropped because the homograph (or the mask) could not be located
  encode_info.json       device, counts, timing, batch-invariance check

N counts only kept rows; meta.csv's `row_idx` points back to the line order of the JSONL.
This is the only script that loads the model. Press Run; no arguments needed.
"""
from __future__ import annotations

import contextlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd

from common import (load_config, load_rows, mask_span, real_token_mask, results_path,
                    span_to_token_positions, to_numpy)


def import_cosmos(cfg):
    """Import the user's wrapper from <repo>/cosmos_tools (tests may pre-register a stub)."""
    if "cosmos_api" not in sys.modules:
        sys.path.insert(0, str(cfg["paths"]["cosmos_tools"]))
    import cosmos_tools.cosmos_api as cosmos_api
    return cosmos_api.Cosmos


def no_grad():
    try:
        import torch
        return torch.inference_mode()
    except ImportError:
        return contextlib.nullcontext()


def _wrapper_positions(cm, tok, row, span):
    """cm.token_index(...) normalised to a sorted list of ints (None if it fails)."""
    try:
        out = to_numpy(cm.token_index(tok, row, tuple(span))).ravel()
        return sorted(int(v) for v in out)
    except Exception as e:  # noqa: BLE001 - diagnostic only
        return f"error: {e}"


def encode_pass(cm, texts, spans, cfg, label, want_token=True):
    """Run cm.encode over all texts. Batches are formed from length-sorted sentences
    (less padding, faster on CPU); results are written back in the original order."""
    ec = cfg["encode"]
    bs = int(ec["batch_size"])
    n = len(texts)
    order = np.argsort([len(t) for t in texts], kind="stable")
    lat = bert_mean = bert_tok = None
    positions = [None] * n
    n_real = np.zeros(n, int)
    mismatches, checked = [], 0
    t0 = time.time()
    for b, start in enumerate(range(0, n, bs)):
        idx = order[start:start + bs]
        with no_grad():
            z, h, tok = cm.encode([texts[i] for i in idx], return_bert=True)
        z = to_numpy(z).astype(np.float32)
        h = to_numpy(h).astype(np.float32)
        offsets = to_numpy(tok["offset_mapping"])
        am = to_numpy(tok["attention_mask"])
        if lat is None:
            lat = np.zeros((n,) + z.shape[1:], np.float16)
            bert_mean = np.zeros((n, h.shape[-1]), np.float32)
            bert_tok = np.zeros((n, h.shape[-1]), np.float32) if want_token else None
        if h.shape[1] != offsets.shape[1]:
            raise RuntimeError(f"BERT states have {h.shape[1]} positions but offset_mapping has "
                               f"{offsets.shape[1]}; they must come from the same tokenization.")
        real = real_token_mask(offsets, am)
        lat[idx] = z.astype(np.float16)
        bert_mean[idx] = (h * real[..., None]).sum(1) / np.maximum(real.sum(1, keepdims=True), 1)
        n_real[idx] = real.sum(1)
        for r, i in enumerate(idx):
            pos = span_to_token_positions(offsets[r], am[r], spans[i])
            positions[i] = pos
            if want_token and pos:
                bert_tok[i] = h[r, pos].mean(0)
            if ec.get("check_wrapper_token_index", True) and b < 3 and hasattr(cm, "token_index"):
                wp = _wrapper_positions(cm, tok, r, spans[i])
                checked += 1
                if wp != pos:
                    mismatches.append((int(i), pos, wp))
        if b % 20 == 0 or start + bs >= n:
            done = min(start + bs, n)
            el = time.time() - t0
            print(f"  [{label}] {done:>6}/{n}  {el:6.0f}s elapsed, ~{el / done * (n - done):5.0f}s left",
                  flush=True)
    if checked:
        print(f"  [{label}] span->token check vs cm.token_index on {checked} rows: "
              f"{len(mismatches)} disagreements" + (f", e.g. {mismatches[:3]}" if mismatches else ""))
    return {"latents": lat, "bert_mean": bert_mean, "bert_token": bert_tok,
            "positions": positions, "n_real_tokens": n_real,
            "wrapper_mismatches": len(mismatches), "wrapper_checked": checked}


def batch_invariance_check(cm, texts, k=4):
    """Latents for a few sentences encoded alone vs together. A large difference would mean
    padding leaks into the latents, so results would depend on batch composition."""
    k = min(k, len(texts))
    with no_grad():
        zb = to_numpy(cm.encode(texts[:k], return_bert=True)[0]).astype(np.float32)
        zs = np.concatenate([to_numpy(cm.encode([t], return_bert=True)[0]).astype(np.float32)
                             for t in texts[:k]])
    return float(np.abs(zb - zs).max()), float(np.abs(zs).mean())


def main():
    cfg = load_config()
    ec = cfg["encode"]
    meta = load_rows(cfg["paths"]["data_file"])
    print(f"Loaded {len(meta)} rows from {cfg['paths']['data_file']}")

    # sanity check on the spans themselves
    span_text = [t[s:e] for t, s, e in zip(meta.text, meta.span_start, meta.span_end)]
    meta["span_text"] = span_text
    meta["span_matches_homograph"] = [st.lower() == str(w).lower() for st, w in zip(span_text, meta.homograph)]
    bad_bounds = (meta.span_start < 0) | (meta.span_end > meta.text.str.len()) | (meta.span_end <= meta.span_start)
    if ec.get("warn_if_span_text_differs", True):
        nm = (~meta.span_matches_homograph).sum()
        if nm:
            ex = meta.loc[~meta.span_matches_homograph, ["homograph", "span_text"]].head(5).values.tolist()
            print(f"  note: {nm} rows where text[span] != homograph (case-insensitive), e.g. {ex}. "
                  "Kept (plurals/inflections are expected from hyperlink anchors).")

    Cosmos = import_cosmos(cfg)
    t0 = time.time()
    cm = Cosmos()
    print(f"Model loaded in {time.time() - t0:.0f}s (device: {getattr(cm, 'device', 'unknown')})")

    texts = meta.text.tolist()
    spans = list(zip(meta.span_start, meta.span_end))
    inv = batch_invariance_check(cm, texts)
    print(f"Batch-invariance check: max |z_batch - z_single| = {inv[0]:.2e} (mean |z| = {inv[1]:.2e})")

    print("Encoding full sentences ...")
    full = encode_pass(cm, texts, spans, cfg, "full", want_token=True)

    masked = [mask_span(t, sp, ec["mask_token"]) for t, sp in zip(texts, spans)]
    print("Encoding ablated sentences (homograph -> %s) ..." % ec["mask_token"])
    abl = encode_pass(cm, [m[0] for m in masked], [m[1] for m in masked], cfg, "ablated", want_token=False)

    meta["token_positions"] = [";".join(map(str, p)) for p in full["positions"]]
    meta["n_subwords"] = [len(p) for p in full["positions"]]
    meta["mask_positions"] = [";".join(map(str, p)) for p in abl["positions"]]
    meta["n_real_tokens"] = full["n_real_tokens"]

    reason = pd.Series("", index=meta.index)
    reason[bad_bounds] = "char_span out of bounds"
    reason[(reason == "") & (meta.n_subwords == 0)] = "homograph token not located (truncated?)"
    n_mask = np.array([len(p) for p in abl["positions"]])
    reason[(reason == "") & (n_mask == 0)] = "[MASK] not located in ablated text (truncated?)"
    reason[(reason == "") & (n_mask > 1)] = "[MASK] split into several tokens (not a special token?)"
    keep = (reason == "").to_numpy()

    excl = meta.loc[~keep, ["row_idx", "homograph", "sense_id", "article_title", "span_text"]].copy()
    excl["reason"] = reason[~keep].values
    excl.to_csv(results_path(cfg, "excluded_rows.csv"), index=False)
    print(f"\nExcluded {int((~keep).sum())} rows (see excluded_rows.csv)")
    if (~keep).any():
        print(excl.reason.value_counts().to_string())

    out = {"latents.npy": full["latents"], "bert_token.npy": full["bert_token"],
           "bert_mean.npy": full["bert_mean"], "latents_ablated.npy": abl["latents"],
           "bert_mean_ablated.npy": abl["bert_mean"]}
    for name, arr in out.items():
        np.save(results_path(cfg, name), arr[keep])
        print(f"  saved {name:<24} {arr[keep].shape} {arr.dtype}")
    meta_k = meta.loc[keep].reset_index(drop=True)
    meta_k.to_csv(results_path(cfg, "meta.csv"), index=False)
    print(f"  saved meta.csv ({len(meta_k)} rows)")

    info = {"n_rows_loaded": int(len(meta)), "n_kept": int(keep.sum()), "n_excluded": int((~keep).sum()),
            "device": str(getattr(cm, "device", "unknown")), "data_file": str(cfg["paths"]["data_file"]),
            "batch_invariance_max_abs_diff": inv[0], "batch_invariance_mean_abs_z": inv[1],
            "wrapper_token_index_mismatches": full["wrapper_mismatches"],
            "wrapper_token_index_checked": full["wrapper_checked"],
            "seconds_total": round(time.time() - t0, 1)}
    with open(results_path(cfg, "encode_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"\nDone in {info['seconds_total']:.0f}s.")


if __name__ == "__main__":
    main()

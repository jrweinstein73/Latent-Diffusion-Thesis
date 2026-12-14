"""
sanity_check.py — week-1 check that encode -> decode round-trips the pilot set.

For every sentence: encode to z0, decode back, and record
  exact_match     decoded text == original (whitespace-normalized)
  homograph_ok    the homograph comes back as a whole word
  cue_ok          the cue word comes back (null when the row has no cue)
  token_acc       share of BERT tokens reproduced in place
Also checks the forward-noise schedule numerically, and denoises a few
sentences from moderate noise so you can eyeball them.

    python thesis/sanity_check.py --data pilot.jsonl --out sanity_results.jsonl

The pilot file is any JSONL in the dataset schema (needs text, homograph;
cue/condition/context_level are used when present).
"""

import argparse
import json
import re
from collections import defaultdict

import torch

from cosmos_tools.cosmos_api import Cosmos


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def has_word(text, word):
    return word is not None and re.search(rf"\b{re.escape(word)}\b", text) is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--checkpoint-dir", default="checkpoints")
    ap.add_argument("--out", default="sanity_results.jsonl")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.data) if l.strip()]
    cm = Cosmos(checkpoint_dir=args.checkpoint_dir, device=args.device)
    print(f"Loaded COSMOS on {cm.device}; {len(rows)} sentences")

    # 1. Schedule check: the code's mu/std must match alpha = 1/(1 + d^2 tan^2).
    t = torch.tensor([0.1, 0.3, 0.5, 0.7, 0.9])
    mu, std = cm.schedule.mu_std(t)
    assert torch.allclose(mu ** 2 + std ** 2, torch.ones_like(mu)), "not variance preserving"
    back = cm.schedule.t_from_log_snr(cm.schedule.log_snr(t))
    assert torch.allclose(back.float(), t, atol=1e-5), "log-SNR inversion wrong"
    print("schedule ok:", {f"t={a:.1f}": f"logSNR={b:.2f}"
                           for a, b in zip(t.tolist(), cm.schedule.log_snr(t).tolist())})

    # 2. Round trip in batches.
    results = []
    for i in range(0, len(rows), args.batch):
        chunk = rows[i:i + args.batch]
        texts = [r["text"] for r in chunk]
        z0, _, tok = cm.encode(texts, return_bert=True)
        decoded, ids = cm.decode(z0, return_ids=True)
        for j, (r, d) in enumerate(zip(chunk, decoded)):
            target = tok["input_ids"][j][tok["attention_mask"][j].bool()].tolist()
            n = min(len(target), len(ids[j]))
            acc = sum(a == b for a, b in zip(target[:n], ids[j][:n])) / max(len(target), 1)
            results.append({
                "id": r.get("id"), "homograph": r.get("homograph"),
                "condition": r.get("condition"), "context_level": r.get("context_level"),
                "text": r["text"], "decoded": d,
                "exact_match": norm(d) == norm(r["text"]),
                "homograph_ok": has_word(d, r.get("homograph")),
                "cue_ok": has_word(d, r.get("cue")) if r.get("cue") else None,
                "token_acc": round(acc, 4),
                "z0_norm": round(z0[j].norm().item(), 2),
            })

    with open(args.out, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 3. Summary, overall and by condition.
    def summarize(rs):
        mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
        cues = [r["cue_ok"] for r in rs if r["cue_ok"] is not None]
        cue = f"{mean(cues):.3f}" if cues else "  n/a"
        return (f"n={len(rs):4d}  exact={mean([r['exact_match'] for r in rs]):.3f}  "
                f"homograph={mean([r['homograph_ok'] for r in rs]):.3f}  cue={cue}  "
                f"token_acc={mean([r['token_acc'] for r in rs]):.3f}")

    print("\nALL       ", summarize(results))
    by = defaultdict(list)
    for r in results:
        by[r["condition"]].append(r)
    for c, rs in sorted(by.items(), key=lambda kv: str(kv[0])):
        print(f"{str(c):10s}", summarize(rs))

    # z0 should look standardized: per-feature mean ~0, std ~1 if the pilot
    # set resembles the data the stats were computed on.
    zs = torch.cat([cm.encode([r["text"] for r in rows[i:i + args.batch]])
                    for i in range(0, min(len(rows), 256), args.batch)])
    print(f"\nnormalized z0: mean={zs.mean():.3f}  std={zs.std():.3f}  (expect ~0, ~1)")

    # 4. Show failures, then a few partial denoising examples.
    bad = [r for r in results if not r["homograph_ok"]][:10]
    if bad:
        print("\nHomograph lost in reconstruction:")
        for r in bad:
            print(f"  {r['text']}\n   -> {r['decoded']}")

    demo = [r["text"] for r in rows[:4]]
    z0 = cm.encode(demo)
    g = torch.Generator(device=cm.device).manual_seed(0)
    for t_start in (0.2, 0.4):
        zt = cm.noise(z0, t_start, generator=g)
        steps = max(1, int(200 * (t_start - 0.05) / 0.95))   # same step size as their sampler
        out = cm.denoise(zt, t_start=t_start, steps=steps, generator=g)
        print(f"\nDenoised from t={t_start} (logSNR={cm.schedule.log_snr(t_start):.2f}), {steps} steps:")
        for a, b in zip(demo, cm.decode(out["x"])):
            print(f"  {a}\n   -> {b}")


if __name__ == "__main__":
    main()

"""End-to-end test of 02 -> 03 -> 04 on synthetic data with a planted sense signal.

Synthetic design (same shapes as the real outputs of 01, N ~ 8000, 30 words):
  * latents = large mean + low-rank structure + article offsets + noise (N, 16, 768)
  * 20 'signal' words: sense shifts the latent along a word-specific direction that lives
    only in slots 3 and 9 (so the slot heatmap should light up there); the ablated latents
    carry 40% of the shift; BERT token > BERT mean > BERT mean ablated in strength
  * 8 'null' words: no sense signal anywhere -> probes must sit at chance
  * 2 words with a tiny minority sense ('plant': 12, 'pitch': 6) -> pair-only
  * articles are sense-specific and carry their own random offset, so a probe that
    could see test articles at training time would get the control task above chance

Checks: planted signal recovered; null words and the control task at chance; grouped CV
never puts an article in two folds (and the ungrouped diagnostic DOES beat chance, showing
the check has teeth); PCA basis orthonormal and uncentered; outputs/figures exist.

Run:  python tests/test_pipeline.py   (set EXP1A_TEST_SMALL=1 for a quick 2,000-row run)
"""
from __future__ import annotations

import json
import os
import runpy
import sys
import tempfile
import time
from pathlib import Path

TESTS = Path(__file__).resolve().parent
EXP = TESTS.parent
sys.path.insert(0, str(EXP))

import numpy as np
import pandas as pd

from common import article_groups, binary_labels, load_config, stable_seed
from probes import GroupLeakError, assert_groups_disjoint, control_labels, make_splits

WORDS = ["bank", "bass", "bat", "bow", "crane", "date", "fair", "file", "jaguar", "lead",
         "match", "mercury", "mole", "mouse", "nail", "palm", "pen", "pupil", "ring", "rock",
         "seal", "spring", "star", "tank", "tie", "watch", "wave", "yard", "plant", "pitch"]
SIGNAL = WORDS[:20]
NULL = WORDS[20:28]
SIGNAL_SLOTS = (2, 8)            # 0-based -> slots 3 and 9 in the 1-16 labelling


def make_synthetic(results: Path, n_target: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    S, D, R = 16, 768, 64
    # ---- rows, senses, articles
    rows = []
    sizes = rng.integers(int(n_target / 30 * 0.4), int(n_target / 30 * 1.6), size=len(WORDS))
    for w, n in zip(WORDS, sizes):
        if w == "plant":
            n_min = 12
        elif w == "pitch":
            n_min = 6
        else:
            ratio = rng.uniform(1, 13)
            n_min = max(25, int(round(n / (1 + ratio))))
        n_maj = max(int(n) - n_min, n_min, 40)
        for sense, cnt in ((f"{w}_A", n_maj), (f"{w}_B", n_min)):
            k = 0
            while k < cnt:
                art = f"{sense}_art{k}"
                m = min(cnt - k, int(rng.geometric(1 / 4)))
                for _ in range(m):
                    text = f"Some sentence about the {w} here."
                    s = text.index(w)
                    rows.append({"homograph": w, "sense_id": sense, "text": text, "span_start": s,
                                 "span_end": s + len(w), "article_title": art})
                k += m
    meta = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    meta.insert(0, "row_idx", np.arange(len(meta)))
    N = len(meta)
    y, _ = binary_labels(meta)
    w_arr = meta.homograph.to_numpy()
    arts, art_inv = np.unique(meta.article_title, return_inverse=True)

    # ---- latents: mean + low-rank + article offset + noise
    B = np.zeros((S * D, R), np.float32)
    sig_mask = np.zeros((S, D), bool)
    sig_mask[list(SIGNAL_SLOTS)] = True
    B[:, :16] = rng.normal(size=(S * D, 16)) * sig_mask.ravel()[:, None]      # signal-slot directions
    B[:, 16:] = rng.normal(size=(S * D, R - 16))
    B, _ = np.linalg.qr(B)
    mean = 0.8 * rng.normal(size=S * D).astype(np.float32)
    coef = 3.0 * rng.normal(size=(N, R)) + 2.0 * rng.normal(size=(len(arts), R))[art_inv]
    shift = np.zeros((N, R))
    shift_bert = {k: np.zeros((N, D)) for k in ("tok", "mean", "abl")}
    for w in SIGNAL:
        m = w_arr == w
        v = np.zeros(R)
        v[:16] = rng.normal(size=16)
        v /= np.linalg.norm(v)
        shift[m] = np.outer(y[m] - 0.5, v) * 12.0
        u = rng.normal(size=D)
        u /= np.linalg.norm(u)
        for k, a in (("tok", 8.0), ("mean", 5.0), ("abl", 2.5)):
            shift_bert[k][m] = np.outer(y[m] - 0.5, u) * a
    noise = lambda: 0.5 * rng.normal(size=(N, S * D)).astype(np.float32)
    lat = mean + (coef + shift) @ B.T + noise()
    lat_abl = mean + (coef + 0.4 * shift) @ B.T + noise()

    art_bert = 0.3 * rng.normal(size=(len(arts), D))[art_inv]
    bert = {k: (rng.normal(size=(N, D)) + art_bert + shift_bert[k]).astype(np.float32) for k in shift_bert}

    results.mkdir(parents=True, exist_ok=True)
    np.save(results / "latents.npy", lat.reshape(N, S, D).astype(np.float16))
    np.save(results / "latents_ablated.npy", lat_abl.reshape(N, S, D).astype(np.float16))
    np.save(results / "bert_token.npy", bert["tok"])
    np.save(results / "bert_mean.npy", bert["mean"])
    np.save(results / "bert_mean_ablated.npy", bert["abl"])
    meta.to_csv(results / "meta.csv", index=False)
    return meta


def unit_checks():
    rng = np.random.default_rng(1)
    # grouped splits never share an article; a hand-made leaky split is caught
    y = rng.integers(0, 2, 300)
    g = rng.integers(0, 60, 300).astype(str)
    for mode in ("stratified_group", "group"):
        sp = make_splits(y, g, 5, mode, 0)
        assert len(sp) == 5
        assert_groups_disjoint(sp, g)
        for tr, te in sp:
            assert not set(g[tr]) & set(g[te])
    try:
        assert_groups_disjoint([(np.arange(0, 200), np.arange(150, 300))], g)
        raise AssertionError("leak not detected")
    except GroupLeakError:
        pass
    # control labels: constant within article, proportions kept, random across seeds
    y = np.r_[np.zeros(240, int), np.ones(60, int)]
    g = np.repeat(np.arange(100), 3).astype(str)
    yc = control_labels(y, g, np.random.default_rng(0))
    assert all(len(set(yc[g == a])) == 1 for a in np.unique(g))
    assert abs(yc.mean() - 0.2) <= 0.02, yc.mean()
    yc2 = control_labels(y, g, np.random.default_rng(1))
    assert (yc != yc2).any()
    assert control_labels(np.r_[0, 1, 1], np.array(["a", "a", "a"]), np.random.default_rng(0)) is None
    print("  ok  unit checks: grouped splits, leak detection, control labels")


def main():
    small = os.environ.get("EXP1A_TEST_SMALL") == "1"
    unit_checks()
    tmp = Path(tempfile.mkdtemp())
    res = tmp / "results"
    os.environ["EXP1A_RESULTS_DIR"] = str(res)
    meta = make_synthetic(res, 2000 if small else 8000)
    print(f"synthetic data: {len(meta)} rows, {meta.homograph.nunique()} words -> {res}")

    timings = {}
    for script in ("02_features.py", "03_probe_clean.py", "04_figures.py"):
        print(f"\n===== {script} =====", flush=True)
        t0 = time.time()
        runpy.run_path(str(EXP / script), run_name="__main__")
        timings[script] = time.time() - t0

    cfg = load_config()
    # ---- PCA
    V = np.load(res / "pca_basis.npy")
    lat = np.load(res / "latents.npy").reshape(len(meta), -1).astype(np.float32)
    assert V.shape == (16 * 768, cfg["features"]["pca_dim"])
    assert np.abs(V.T @ V - np.eye(V.shape[1])).max() < 1e-4, "basis not orthonormal"
    assert np.allclose(np.load(res / "pca_full.npy"), lat @ V, atol=1e-2), "projection is not X @ V"
    mu = lat.mean(0)
    assert abs(V[:, 0] @ mu / np.linalg.norm(mu)) > 0.9, "PC1 should follow the mean (uncentered)"
    s = np.load(res / "pca_singular_values.npy")
    assert np.all(np.diff(s) <= 1e-6), "singular values not sorted"
    print("\n  ok  PCA: orthonormal, uncentered, projection = X @ V")

    # ---- word groups
    wg = pd.read_csv(res / "1a_word_groups.csv").set_index("word")["group"]
    assert wg["plant"] == "pair-only" and wg["pitch"] == "pair-only"
    assert (wg.drop(["plant", "pitch"]) == "probe").all()

    # ---- per-word probes
    per = pd.read_csv(res / "1a_per_homograph.csv")
    assert set(per.word) == set(SIGNAL + NULL)
    get = lambda rep, words, col="bacc_mean": per[(per.representation == rep) & per.word.isin(words)][col]
    report = {r: (get(r, SIGNAL).mean(), get(r, NULL).mean()) for r in per.representation.unique()}
    for r, (sig, nul) in report.items():
        print(f"  {r:<18} signal words {sig:.3f}   null words {nul:.3f}")
    assert get("cosmos_full", SIGNAL).mean() > 0.80, "planted signal not recovered (COSMOS)"
    assert get("bert_token", SIGNAL).mean() > 0.85
    for r in per.representation.unique():
        assert abs(get(r, NULL).mean() - 0.5) < 0.06, f"null words not at chance for {r}"
    assert get("cosmos_full", SIGNAL).mean() > get("cosmos_ablated", SIGNAL).mean() + 0.03
    assert get("bert_token", SIGNAL).mean() > get("bert_mean", SIGNAL).mean() > get("bert_mean_ablated", SIGNAL).mean()
    ctrl = per.control_bacc_mean
    print(f"  control task (grouped CV): mean {ctrl.mean():.3f}, range [{ctrl.min():.3f}, {ctrl.max():.3f}]")
    assert abs(ctrl.mean() - 0.5) < 0.03, "control task should be at chance"
    ung = per.control_ungrouped_bacc
    print(f"  control task scored WITHOUT grouping (leakage diagnostic): mean {ung.mean():.3f}")
    assert ung.mean() > ctrl.mean() + 0.05, "article memorisation should show up when CV ignores articles"
    assert (per.selectivity - (per.bacc_mean - per.control_bacc_mean)).abs().max() < 1e-12
    print("  ok  per-word: signal recovered, null words + control at chance, ablation lowers COSMOS")

    # ---- re-derive the folds independently and check article disjointness for every word
    y, _ = binary_labels(meta)
    g = article_groups(meta)
    n_checked = 0
    for w in SIGNAL + NULL:
        m = meta.homograph.to_numpy() == w
        sp = make_splits(y[m], g[m], cfg["cv"]["outer_folds"], cfg["cv"]["splitter"],
                         stable_seed(cfg["seed"], "split", w))
        assert_groups_disjoint(sp, g[m])
        n_checked += len(sp)
    print(f"  ok  {n_checked} outer folds re-derived: no article in two folds")

    # ---- slots
    sl = pd.read_csv(res / "1a_slots.csv")
    sig_slots = sl[sl.word.isin(SIGNAL)].groupby("slot").bacc_mean.mean()
    top2 = set(sig_slots.sort_values().index[-2:])
    print(f"  slot bacc on signal words: top slots {sorted(top2)}, "
          f"planted {[s + 1 for s in SIGNAL_SLOTS]}, others mean {sig_slots.drop(list(top2)).mean():.3f}")
    assert top2 == {s + 1 for s in SIGNAL_SLOTS}
    assert abs(sig_slots.drop(list(top2)).mean() - 0.5) < 0.05

    # ---- pair probe
    lo = pd.read_csv(res / "1a_pair_loho.csv")
    pairs = pd.read_csv(res / "1a_pairs.csv")
    assert set(lo.held_out_word) >= set(SIGNAL + NULL)
    assert (pairs.i != pairs.j).all()
    assert not (meta.article_title.to_numpy()[pairs.i] == meta.article_title.to_numpy()[pairs.j]).any()
    cnt = pairs.groupby(["word", "same"]).size().unstack()
    assert (cnt[0] == cnt[1]).all(), "same/different pairs should be balanced per word"
    assert pairs.groupby("word").size().max() <= 2 * cfg["pair_probe"]["pairs_per_type"]
    ps = lo[(lo.representation == "bert_token") & lo.held_out_word.isin(SIGNAL)].bacc.mean()
    pn = lo[(lo.representation == "bert_token") & lo.held_out_word.isin(NULL)].bacc.mean()
    pc = lo[(lo.representation == "cosmos_full") & lo.held_out_word.isin(SIGNAL)].bacc.mean()
    print(f"  pair probe (held-out word): BERT token signal {ps:.3f} / null {pn:.3f}; COSMOS signal {pc:.3f}")
    assert ps > 0.6 and abs(pn - 0.5) < 0.08

    # ---- balanced check, gap, figures, table
    bal = pd.read_csv(res / "1a_balanced_check.csv")
    assert len(bal) == len(per)
    gap = pd.read_csv(res / "1a_ablation_gap.csv").set_index("word")
    assert gap.loc[SIGNAL, "gap_cosmos"].mean() > 0.03 and abs(gap.loc[NULL, "gap_cosmos"].mean()) < 0.05
    for f in ("fig1_per_homograph.pdf", "fig2_slot_heatmap.pdf", "fig3_pair_loho.pdf", "table_1a_summary.tex"):
        assert (res / f).stat().st_size > 1000, f
    print("  ok  balanced check, ablation gap, figures and LaTeX table written")

    with open(res / "test_timings.json", "w") as f:
        json.dump(timings, f, indent=2)
    print("\nTimings:", {k: f"{v:.0f}s" for k, v in timings.items()})
    print(f"Outputs left in {res}")
    print("\nALL PIPELINE TESTS PASSED")


if __name__ == "__main__":
    main()

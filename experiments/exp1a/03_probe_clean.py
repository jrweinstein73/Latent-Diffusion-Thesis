"""03 - All probes and controls -> CSVs.

Reads results/meta.csv, features.json and the arrays it points to. Writes:
  1a_per_homograph.csv   word x representation: bacc, AUC (mean/SD over folds), control bacc,
                         selectivity, n per sense, ...
  1a_slots.csv           word x slot (each 768-dim slot alone)
  1a_pair_loho.csv       held-out word x representation (WiC-style same-sense pair probe)
  1a_pairs.csv           the sampled pairs themselves (fixed seed; for reproducibility)
  1a_balanced_check.csv  50/50-downsampled rerun, next to the full-data bacc
  1a_ablation_gap.csv    full minus ablated bacc, COSMOS (PCA) and BERT mean-pooled
  1a_word_groups.csv     which words got per-word probes and which are pair-only
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import article_groups, binary_labels, load_config, results_path, stable_seed, word_groups
from probes import pair_features, pair_loho_one, run_balanced, run_probe, sample_pairs


def load_representations(cfg, names):
    with open(results_path(cfg, "features.json")) as f:
        man = json.load(f)
    reps = {}
    for n in names:
        e = man[n]
        arr = np.load(results_path(cfg, e["file"]), mmap_mode="r")
        reps[n] = np.ascontiguousarray(arr[:, e["slot"], :] if "slot" in e else arr, dtype=np.float32)
    return reps


def _word_job(word, rep, X, y, g, cfg, do_control, sense_map):
    seed = cfg["seed"]
    res = run_probe(X, y, g, cfg, split_seed=stable_seed(seed, "split", word),
                    control_seed=stable_seed(seed, "ctrl", word), do_control=do_control)
    s0, s1 = sense_map[word]
    return {"word": word, "representation": rep, "sense_0": s0, "sense_1": s1,
            "n_sense_0": int((y == 0).sum()), "n_sense_1": int((y == 1).sum()),
            "n_articles": int(len(np.unique(g))), "dim": int(X.shape[1]), **res}


def _balanced_job(word, rep, X, y, g, cfg):
    return {"word": word, "representation": rep,
            **run_balanced(X, y, g, cfg, seed=stable_seed(cfg["seed"], "balanced", word))}


def _pair_job(rep, held_out, F, same, pw, cfg):
    return {"held_out_word": held_out, "representation": rep,
            **pair_loho_one(F, same, pw, held_out, cfg, seed=stable_seed(cfg["seed"], "pair", held_out))}


def main():
    cfg = load_config()
    t_all = time.time()
    # only empty cells count as missing (a title like "NA" or "None" stays a real title)
    meta = pd.read_csv(results_path(cfg, "meta.csv"), keep_default_na=False, na_values=[""])
    meta["sense_id"] = meta["sense_id"].astype(str)
    y, sense_map = binary_labels(meta)
    groups = article_groups(meta)
    wg = word_groups(meta, cfg)
    wg["table"].to_csv(results_path(cfg, "1a_word_groups.csv"), index=False)
    words_col = meta["homograph"].to_numpy()
    probe_words = wg["probe"]
    rc = cfg["representations"]
    par = Parallel(n_jobs=cfg["runtime"]["n_jobs"], verbose=0)

    def per_word_table(rep_names, do_control, label, run_cfg=cfg):
        reps = load_representations(cfg, rep_names)
        jobs = []
        for w in probe_words:
            m = words_col == w
            for r in rep_names:
                jobs.append(delayed(_word_job)(w, r, reps[r][m], y[m], groups[m], run_cfg, do_control, sense_map))
        t0 = time.time()
        print(f"{label}: {len(jobs)} probe runs ({len(probe_words)} words x {len(rep_names)} reps) ...", flush=True)
        df = pd.DataFrame(par(jobs))
        print(f"  done in {time.time() - t0:.0f}s")
        return df

    # ---- per-word probes, main representations -------------------------------------
    main_reps = list(rc["per_word"])
    per = per_word_table(main_reps, True, "Per-word probes")
    per.to_csv(results_path(cfg, "1a_per_homograph.csv"), index=False)

    # ---- slots ---------------------------------------------------------------------
    if rc.get("slots", True):
        with open(results_path(cfg, "features.json")) as f:
            slot_names = sorted(k for k in json.load(f) if k.startswith("slot_"))
        slot_cfg = dict(cfg, control=dict(cfg["control"], ungrouped_diagnostic=False,
                                          n_repeats=rc.get("slot_control_repeats", 1)))
        slots = per_word_table(slot_names, rc.get("slot_control", True), "Slot probes", slot_cfg)
        slots.insert(2, "slot", slots["representation"].str.replace("slot_", "").astype(int))
        slots.to_csv(results_path(cfg, "1a_slots.csv"), index=False)

    # ---- ablation gap --------------------------------------------------------------
    piv = per.pivot(index="word", columns="representation", values="bacc_mean")
    gap = pd.DataFrame(index=piv.index)
    if {"cosmos_full", "cosmos_ablated"} <= set(piv.columns):
        gap["cosmos_full"], gap["cosmos_ablated"] = piv["cosmos_full"], piv["cosmos_ablated"]
        gap["gap_cosmos"] = piv["cosmos_full"] - piv["cosmos_ablated"]
    if {"bert_mean", "bert_mean_ablated"} <= set(piv.columns):
        gap["bert_mean"], gap["bert_mean_ablated"] = piv["bert_mean"], piv["bert_mean_ablated"]
        gap["gap_bert_mean"] = piv["bert_mean"] - piv["bert_mean_ablated"]
    gap.reset_index().to_csv(results_path(cfg, "1a_ablation_gap.csv"), index=False)

    # ---- 50/50 downsampled robustness check -----------------------------------------
    if cfg["balanced_check"].get("enabled", True):
        reps = load_representations(cfg, main_reps)
        jobs = [delayed(_balanced_job)(w, r, reps[r][words_col == w], y[words_col == w],
                                       groups[words_col == w], cfg)
                for w in probe_words for r in main_reps]
        t0 = time.time()
        print(f"Balanced 50/50 check: {len(jobs)} runs ...", flush=True)
        bal = pd.DataFrame(par(jobs))
        bal = bal.merge(per[["word", "representation", "bacc_mean"]].rename(columns={"bacc_mean": "bacc_full_data"}),
                        on=["word", "representation"])
        bal["diff_vs_full"] = bal["bacc_mean"] - bal["bacc_full_data"]
        bal.to_csv(results_path(cfg, "1a_balanced_check.csv"), index=False)
        print(f"  done in {time.time() - t0:.0f}s")

    # ---- pair probe, leave one homograph out ----------------------------------------
    pair_words = probe_words + wg["pair_only"]
    pairs = sample_pairs(words_col, y, groups, pair_words, cfg, seed=cfg["seed"])
    pairs.to_csv(results_path(cfg, "1a_pairs.csv"), index=False)
    counts = pairs.groupby(["word", "pair_type"]).size().unstack(fill_value=0)
    print(f"Pair probe: {len(pairs)} pairs over {pairs.word.nunique()} words "
          f"(median per word: {int(counts.sum(axis=1).median())})")
    pair_reps = list(cfg["pair_probe"]["representations"])
    reps = load_representations(cfg, pair_reps)
    same = pairs["same"].to_numpy()
    pw = pairs["word"].to_numpy()
    t0 = time.time()
    rows = []
    for r in pair_reps:
        F = pair_features(reps[r], pairs["i"].to_numpy(), pairs["j"].to_numpy())
        rows += par(delayed(_pair_job)(r, w, F, same, pw, cfg) for w in pairs.word.unique())
    loho = pd.DataFrame(rows)
    loho["word_group"] = np.where(loho.held_out_word.isin(probe_words), "probe", "pair-only")
    loho = loho.merge(counts.add_prefix("n_").reset_index().rename(columns={"word": "held_out_word"}),
                      on="held_out_word", how="left")
    loho.to_csv(results_path(cfg, "1a_pair_loho.csv"), index=False)
    print(f"  done in {time.time() - t0:.0f}s")

    # ---- console summary -------------------------------------------------------------
    print("\nMean over per-word-probe words (balanced accuracy; chance = 0.50):")
    cols = ["bacc_mean", "auc_mean"] + [c for c in ("control_bacc_mean", "selectivity",
                                                     "control_ungrouped_bacc") if c in per]
    print(per.groupby("representation")[cols].mean().reindex(main_reps).round(3).to_string())
    print("\nAblation gap (mean over words):")
    print(gap.filter(like="gap_").mean().round(3).to_string())
    print("\nPair probe (mean bacc over held-out words):")
    print(loho.groupby("representation")["bacc"].mean().reindex(pair_reps).round(3).to_string())
    print(f"\nAll done in {time.time() - t_all:.0f}s. CSVs in {cfg['paths']['results_dir']}")


if __name__ == "__main__":
    main()

"""Shared helpers for Experiment 1A: config, data loading, word filtering, CV groups,
and the char_span -> token logic used by 01_encode.py.

Nothing here touches the model, so it can be imported and tested anywhere.
"""
from __future__ import annotations

import json
import os
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------- config --
def load_config(path: Path | None = None) -> dict:
    """Read config.yaml and turn every entry under `paths` into an absolute Path.

    Two environment variables override paths (used by the tests, harmless otherwise):
    EXP1A_RESULTS_DIR and EXP1A_DATA_FILE.
    """
    path = Path(path) if path else HERE / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base = path.resolve().parent
    cfg["paths"] = {k: (base / v).resolve() for k, v in cfg["paths"].items()}
    if os.environ.get("EXP1A_RESULTS_DIR"):
        cfg["paths"]["results_dir"] = Path(os.environ["EXP1A_RESULTS_DIR"]).resolve()
    if os.environ.get("EXP1A_DATA_FILE"):
        cfg["paths"]["data_file"] = Path(os.environ["EXP1A_DATA_FILE"]).resolve()
    cfg["paths"]["results_dir"].mkdir(parents=True, exist_ok=True)
    return cfg


def results_path(cfg: dict, name: str) -> Path:
    return cfg["paths"]["results_dir"] / name


def stable_seed(*parts) -> int:
    """Deterministic 32-bit seed from any mix of ints/strings (unlike hash(), stable across runs)."""
    return zlib.crc32("|".join(map(str, parts)).encode("utf-8")) & 0x7FFFFFFF


# ----------------------------------------------------------------------- data --
REQUIRED_FIELDS = ("homograph", "sense_id", "text", "char_span", "article_title")


def load_rows(data_file: Path) -> pd.DataFrame:
    """Load the JSONL in file order. `row_idx` is the 0-based line order of valid rows
    and is the key every later array is aligned to."""
    records, bad = [], []
    with open(data_file, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                bad.append((line_no, f"JSON error: {e}"))
                continue
            rec.setdefault("article_title", None)   # missing title -> singleton CV group
            missing = [k for k in REQUIRED_FIELDS if k != "article_title" and rec.get(k) is None]
            if missing:
                bad.append((line_no, f"missing {missing}"))
                continue
            rec["_line_no"] = line_no
            records.append(rec)
    if bad:
        print(f"[load_rows] skipped {len(bad)} malformed lines, e.g. {bad[:3]}")
    df = pd.DataFrame.from_records(records)
    df["span_start"] = df["char_span"].map(lambda s: int(s[0]))
    df["span_end"] = df["char_span"].map(lambda s: int(s[1]))
    df = df.drop(columns=["char_span"])
    df["sense_id"] = df["sense_id"].astype(str)
    df.insert(0, "row_idx", np.arange(len(df)))
    return df


def article_groups(meta: pd.DataFrame) -> np.ndarray:
    """CV group per row = article_title. A missing title becomes its own singleton group,
    so it can never leak, but is also never pooled with anything."""
    t = meta["article_title"]
    return np.where(t.isna() | (t.astype(str).str.strip() == ""),
                    "__no_article__" + meta["row_idx"].astype(str),
                    t.astype(str)).astype(object)


def binary_labels(meta: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Per word, map its two sense_ids to 0/1 (sorted order, so it is reproducible).
    Returns y and {word: (sense_for_0, sense_for_1)}."""
    meta = meta.reset_index(drop=True)        # positions == index from here on
    y = np.full(len(meta), -1, dtype=int)
    mapping = {}
    for w, sub in meta.groupby("homograph", sort=True):
        senses = sorted(sub["sense_id"].unique())
        if len(senses) == 1:
            mapping[w] = (senses[0], None)
            y[sub.index.to_numpy()] = 0
            continue
        if len(senses) > 2:
            raise ValueError(f"word {w!r} has {len(senses)} senses; Expects 2: {senses}")
        mapping[w] = tuple(senses)
        y[sub.index.to_numpy()] = (sub["sense_id"] == senses[1]).astype(int).to_numpy()
    return y, mapping


def word_groups(meta: pd.DataFrame, cfg: dict, verbose: bool = True) -> dict:
    """Split words into 'probe' (per-word probe + pair probe) and 'pair_only'.
    A word whose smaller sense has < min_minority_sense sentences is pair-only.
    Words with a single sense present are dropped everywhere."""
    wc = cfg["words"]
    thr = int(wc["min_minority_sense"])
    counts = meta.groupby(["homograph", "sense_id"]).size().unstack(fill_value=0)
    table = []
    probe, pair_only, dropped = [], [], []
    for w, row in counts.iterrows():
        nz = row[row > 0]
        n_min = int(nz.min()) if len(nz) else 0
        n_max = int(nz.max()) if len(nz) else 0
        if w in wc.get("exclude", []):
            status = "excluded (config)"
            dropped.append(w)
        elif len(nz) < 2:
            status = "dropped (only one sense present)"
            dropped.append(w)
        elif w in wc.get("force_pair_only", []) or n_min < thr:
            status = "pair-only"
            pair_only.append(w)
        else:
            status = "probe"
            probe.append(w)
        table.append((w, n_max, n_min, n_max / max(n_min, 1), status))
    tab = pd.DataFrame(table, columns=["word", "n_major", "n_minor", "ratio", "group"])
    if verbose:
        print(f"\nWord groups (threshold: smaller sense >= {thr}):")
        print(tab.sort_values(["group", "word"]).to_string(index=False, float_format="%.1f"))
        print(f"\n  per-word probe ({len(probe)}): {', '.join(probe) or '-'}")
        print(f"  pair-only      ({len(pair_only)}): {', '.join(pair_only) or '-'}")
        if dropped:
            print(f"  dropped        ({len(dropped)}): {', '.join(dropped)}")
        for w in wc.get("watch_words", []):
            hit = tab[tab.word == w]
            msg = hit.iloc[0]["group"] if len(hit) else "not in dataset"
            print(f"  watch word {w!r}: {msg}")
        print()
    return {"probe": probe, "pair_only": pair_only, "dropped": dropped, "table": tab}


# ---------------------------------------------------------- span -> tokens ----
def real_token_mask(offsets: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    """True for real word-piece tokens: attended and with a non-empty character span.
    [CLS]/[SEP]/[PAD] get offset (0, 0) from HF fast tokenizers, so they drop out.
    An in-text [MASK] keeps its real offsets, so it counts as a real token."""
    offsets = np.asarray(offsets)
    return (np.asarray(attention_mask) > 0) & (offsets[..., 1] > offsets[..., 0])


def span_to_token_positions(offsets: np.ndarray, attention_mask: np.ndarray,
                            span: tuple[int, int]) -> list[int]:
    """Token positions whose character range overlaps [start, end) of the span.
    `offsets` is one row of offset_mapping, shape (L, 2). Empty list if not found
    (e.g. the span was cut off by truncation)."""
    s, e = int(span[0]), int(span[1])
    offsets = np.asarray(offsets)
    real = real_token_mask(offsets, attention_mask)
    hit = real & (offsets[:, 0] < e) & (offsets[:, 1] > s)
    return np.flatnonzero(hit).tolist()


def mask_span(text: str, span: tuple[int, int], mask_token: str = "[MASK]") -> tuple[str, tuple[int, int]]:
    """Replace text[start:end] with mask_token. Returns the new text and the mask's span."""
    s, e = int(span[0]), int(span[1])
    new = text[:s] + mask_token + text[e:]
    return new, (s, s + len(mask_token))


def to_numpy(x):
    """torch tensor / list / numpy -> numpy (no torch import needed)."""
    if hasattr(x, "detach"):
        x = x.detach()
        if hasattr(x, "float") and str(getattr(x, "dtype", "")).startswith("torch.bfloat16"):
            x = x.float()
        x = x.cpu().numpy()
    return np.asarray(x)

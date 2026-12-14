"""Tests for 01_encode.py: char_span -> token logic, [MASK] substitution, mean pooling,
exclusion of unlocatable rows, and a full run of 01 against the stub wrapper.

Run:  python tests/test_encode.py      (or press Run in VS Code)
"""
from __future__ import annotations

import json
import os
import runpy
import sys
import tempfile
from pathlib import Path

TESTS = Path(__file__).resolve().parent
EXP = TESTS.parent
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(TESTS))

import numpy as np
import pandas as pd

from common import mask_span, real_token_mask, span_to_token_positions

import stub_cosmos

tok = stub_cosmos.load_tokenizer(max_length=64)
print("tokenizer:", tok._exp1a_source)


def positions(text, span):
    enc = tok([text], return_offsets_mapping=True, return_tensors="np")
    return span_to_token_positions(enc["offset_mapping"][0], enc["attention_mask"][0], span), enc


def pieces(enc, pos):
    return [tok.convert_ids_to_tokens(int(enc["input_ids"][0][p])) for p in pos]


def test_span_cases():
    cases = [
        ("The plant grew near the window.", "plant"),
        ("Plant cells have walls.", "Plant"),                      # span at start (after [CLS])
        ("They closed the power plant.", "plant"),                 # word followed by punctuation
        ("Every houseplant needs light.", "houseplant"),           # likely split into ## pieces
        ("He played (bass) in a band.", "bass"),                   # brackets around the word
        ("A crane, then cranes.", "cranes"),                        # inflected anchor
        ("Jaguar", "Jaguar"),                                       # whole text is the word
    ]
    for text, word in cases:
        s = text.index(word) if word != "cranes" else text.rindex(word)
        pos, enc = positions(text, (s, s + len(word)))
        got = "".join(p.replace("##", "") for p in pieces(enc, pos))
        assert pos, f"no tokens for {word!r} in {text!r}"
        assert got == word, f"{text!r}: pieces {pieces(enc, pos)} reassemble to {got!r} != {word!r}"
        assert 0 not in pos, "[CLS] must never be selected"
        print(f"  ok  {word!r:14} -> positions {pos} pieces {pieces(enc, pos)}")
    # a multi-piece example must exist, otherwise subword averaging is untested
    pos, _ = positions("Every houseplant needs light.", (6, 16))
    assert len(pos) > 1 or tok._exp1a_source == "bert-base-cased", "expected a split word"


def test_partial_overlap_and_outside():
    text = "The plant grew."
    pos, _ = positions(text, (5, 7))          # "la" inside "plant" -> still the plant token(s)
    assert pos
    pos_out, _ = positions(text, (100, 105))  # outside the text -> nothing
    assert pos_out == []


def test_mask_substitution():
    for text, word in [("The plant grew near the window.", "plant"), ("Plant cells grow.", "Plant"),
                       ("They closed the power plant.", "plant"), ("Every houseplant needs light.", "houseplant")]:
        s = text.index(word)
        new, mspan = mask_span(text, (s, s + len(word)))
        assert new[mspan[0]:mspan[1]] == "[MASK]"
        assert new.replace("[MASK]", word, 1) == text
        pos, enc = positions(new, mspan)
        assert len(pos) == 1, f"[MASK] should be exactly one token, got {pieces(enc, pos)}"
        assert int(enc["input_ids"][0][pos[0]]) == tok.mask_token_id
        assert (enc["input_ids"][0] == tok.mask_token_id).sum() == 1
        # the word itself must be gone
        assert word not in tok.convert_ids_to_tokens(enc["input_ids"][0].tolist())
    print("  ok  [MASK] substitution -> one mask token, word removed")


def test_real_token_mask():
    enc = tok(["Short one.", "A somewhat longer second sentence here."], padding=True,
              return_offsets_mapping=True, return_tensors="np")
    real = real_token_mask(enc["offset_mapping"], enc["attention_mask"])
    ids = enc["input_ids"]
    special = np.isin(ids, [tok.cls_token_id, tok.sep_token_id, tok.pad_token_id])
    assert not (real & special).any(), "CLS/SEP/PAD counted as real"
    assert (real | special).all(), "a real word piece was dropped"
    # mask-aware mean equals the mean over the unpadded single-sentence encoding
    h = np.random.default_rng(0).normal(size=ids.shape + (4,))
    m = (h * real[..., None]).sum(1) / real.sum(1, keepdims=True)
    for r in range(2):
        assert np.allclose(m[r], h[r][real[r]].mean(0))
    print("  ok  real-token mask excludes CLS/SEP/PAD")


def test_full_encode_run():
    """Run 01_encode.py end to end on a small JSONL with the stub wrapper."""
    tmp = Path(tempfile.mkdtemp())
    rows = []
    texts = [("The plant grew near the window.", "plant", "plant_bio", "Botany"),
             ("They closed the power plant in 1990.", "plant", "plant_factory", "Energy"),
             ("Every houseplant needs light.", "houseplant", "s1", "Gardening"),
             ("He played bass in a band.", "bass", "bass_music", None),           # null title
             ("The bass swam upstream.", "bass", "bass_fish", "Fish"),
             (("Filler words go on and on " * 30) + "then the bank flooded.", "bank", "bank_river", "Rivers"),
             ("Plants grew.", "plant", "plant_bio", "Botany")]                   # span text 'Plant' vs 'Plants'
    for k, (t, w, sid, art) in enumerate(texts):
        s = t.rindex(w) if w != "plant" or "Plants" not in t else 0
        e = s + (len(w) if "Plants" not in t else 6)
        rows.append({"id": k, "homograph": w, "sense_id": sid, "text": t, "char_span": [s, e],
                     "article_title": art, "extra": None})
    data = tmp / "data.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    os.environ["EXP1A_DATA_FILE"] = str(data)
    os.environ["EXP1A_RESULTS_DIR"] = str(tmp / "results")
    sys.modules["cosmos_api"] = stub_cosmos
    runpy.run_path(str(EXP / "01_encode.py"), run_name="__main__")
    res = tmp / "results"
    meta = pd.read_csv(res / "meta.csv")
    excl = pd.read_csv(res / "excluded_rows.csv")
    lat = np.load(res / "latents.npy")
    assert lat.shape == (len(meta), 16, 768) and lat.dtype == np.float16
    assert np.load(res / "latents_ablated.npy").shape == lat.shape
    for f in ("bert_token.npy", "bert_mean.npy", "bert_mean_ablated.npy"):
        a = np.load(res / f)
        assert a.shape == (len(meta), 768) and np.isfinite(a).all(), f
    assert len(excl) == 1 and "bank" in excl.homograph.tolist(), "long sentence should be excluded (truncated)"
    assert (meta.row_idx.tolist() == [0, 1, 2, 3, 4, 6]), meta.row_idx.tolist()
    info = json.loads((res / "encode_info.json").read_text())
    assert info["wrapper_token_index_mismatches"] == 0, info
    assert info["batch_invariance_max_abs_diff"] < 1e-4
    # bert_token for the split word = mean of the per-piece states, check against a direct encode
    cm = stub_cosmos.Cosmos()
    z, h, t = cm.encode(["Every houseplant needs light."])
    pos = span_to_token_positions(t["offset_mapping"][0], t["attention_mask"][0], (6, 16))
    assert np.allclose(np.load(res / "bert_token.npy")[2], h[0, pos].mean(0), atol=1e-5)
    print(f"  ok  01_encode.py end to end: {len(meta)} kept, {len(excl)} excluded ({excl.reason.iloc[0]})")
    for k in ("EXP1A_DATA_FILE", "EXP1A_RESULTS_DIR"):
        os.environ.pop(k)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print("\nALL ENCODE TESTS PASSED")

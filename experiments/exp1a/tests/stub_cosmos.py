"""Stand-in for cosmos_tools/cosmos_api.py, used only by the tests.

It loads a REAL Hugging Face fast BERT tokenizer: bert-base-cased if it is cached or
downloadable, otherwise a cased WordPiece tokenizer trained on the spot (same special
tokens, ## continuation pieces and offset_mapping behaviour, smaller vocabulary).
The "model" is deterministic random features, so only shapes and alignment are tested.
"""
from __future__ import annotations

import numpy as np

_CORPUS = """The plant grew near the window. The power plant closed in 1990. A bass guitar and a
bass fish. He played bass in a band. The bank of the river flooded; the bank raised rates.
Photosynthesis happens in every house and plant. Nuclear reactors and hydroelectric dams
generate electricity. Mercury is a planet and an element. Jaguar the carmaker and the
jaguar of the Amazon. Crane birds nest near cranes on construction sites.""".split("\n")


_CACHE = {}


def load_tokenizer(max_length: int = 64):
    """Cached: WordPiece training is not guaranteed to give identical ids twice."""
    if max_length in _CACHE:
        return _CACHE[max_length]
    from transformers import BertTokenizerFast
    try:
        tok = BertTokenizerFast.from_pretrained("bert-base-cased")
        tok._exp1a_source = "bert-base-cased"
    except Exception:  # offline: train a small cased WordPiece vocab
        from tokenizers import BertWordPieceTokenizer
        import tempfile, os
        wp = BertWordPieceTokenizer(lowercase=False, strip_accents=False)
        wp.train_from_iterator(_CORPUS * 50, vocab_size=400, min_frequency=1,
                               special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"])
        tok = BertTokenizerFast(tokenizer_object=wp._tokenizer, do_lower_case=False,
                                unk_token="[UNK]", sep_token="[SEP]", pad_token="[PAD]",
                                cls_token="[CLS]", mask_token="[MASK]")
        tok._exp1a_source = "locally trained cased WordPiece (bert-base-cased unavailable)"
    tok.model_max_length = max_length
    _CACHE[max_length] = tok
    return tok


class Cosmos:
    def __init__(self, n_latents=16, dim=768, max_length=64):
        self.tokenizer = load_tokenizer(max_length)
        self.device = "stub-cpu"
        rng = np.random.default_rng(0)
        self.emb = rng.normal(size=(self.tokenizer.vocab_size + 10, dim)).astype(np.float32)
        self.proj = rng.normal(size=(dim, n_latents * dim)).astype(np.float32) / np.sqrt(dim)
        self.n_latents, self.dim = n_latents, dim
        self.max_length = max_length

    def encode(self, texts, return_bert=True):
        tok = self.tokenizer(list(texts), padding=True, truncation=True, max_length=self.max_length,
                             return_offsets_mapping=True, return_tensors="np")
        ids, am = tok["input_ids"], tok["attention_mask"]
        h = self.emb[ids] * am[..., None]
        # crude "context": add the masked sentence mean to every position
        ctx = h.sum(1, keepdims=True) / am.sum(1, keepdims=True)[..., None]
        h = (h + 0.5 * ctx).astype(np.float32)
        z = (ctx[:, 0] @ self.proj).reshape(len(texts), self.n_latents, self.dim)
        return (z, h, tok) if return_bert else z

    def token_index(self, tok, row, char_span):
        """Independent implementation (via char_to_token) for the cross-check in 01."""
        s, e = char_span
        out = []
        for c in range(s, e):
            t = tok.char_to_token(row, c)
            if t is not None and t not in out:
                out.append(t)
        return out

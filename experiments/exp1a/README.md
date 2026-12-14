# Experiment 1A: linear recoverability of homograph senses from COSMOS latents

## Setup

```
pip install numpy pandas scikit-learn matplotlib pyyaml joblib
```

`01_encode.py` also needs whatever `cosmos_tools/cosmos_api.py` already needs (torch,
transformers, the COSMOS repo and checkpoints). Scripts 02–04 do not import torch.

Set `paths.data_file` in `config.yaml` to dataset file before running.

## Run order

Press Run on each script in turn (or `python 01_encode.py` and so on). Every script reads
the previous one's outputs from `results/`.

| step | script | uses model | what it does |
|---|---|---|---|
| 1 | `01_encode.py` | yes | full + [MASK]-ablated encodes → `latents*.npy`, `bert_*.npy`, `meta.csv` |
| 2 | `02_features.py` | no | uncentered PCA-256 (`pca_basis.npy`, `pca_full.npy`, `pca_ablated.npy`), `features.json` |
| 3 | `03_probe_clean.py` | no | all probes and controls → `1a_*.csv` |
| 4 | `04_figures.py` | no | `fig1–3*.pdf`, `table_1a_summary.tex` |

Tests: run `python tests/test_encode.py` and `python tests/test_pipeline.py`. Neither needs
the model. Setting `EXP1A_TEST_SMALL=1` gives a quicker pipeline run. Test outputs go to a
temporary folder, never to `results/`.

## Code structure

Data flow: JSONL → `01` → arrays + `meta.csv` → `02` → PCA features + `features.json`
→ `03` → `1a_*.csv` → `04` → figures + LaTeX table. The numbered scripts only
orchestrate. The reusable logic lives in two modules, `common.py` and `probes.py`, so
that the tests can import and check it directly.

### `common.py`: shared helpers, no model and no probing
| function | what it does |
|---|---|
| `load_config` | reads `config.yaml` and resolves every path relative to this folder. The env vars `EXP1A_RESULTS_DIR` / `EXP1A_DATA_FILE` override paths (used by the tests). |
| `results_path` | builds a path inside `results/` |
| `stable_seed` | deterministic seed from any mix of strings and ints (CRC32), so word *w* gets the same folds and control labels on every run and in every representation |
| `load_rows` | reads the JSONL in file order, skips and logs malformed lines, splits `char_span` into `span_start`/`span_end`, and adds `row_idx` |
| `article_groups` | CV group per row = `article_title`. A missing title becomes its own singleton group. |
| `binary_labels` | maps each word's two `sense_id`s to 0/1 (sorted, so reproducible) |
| `word_groups` | splits words into per-word-probe vs pair-only by the minority-sense threshold and prints the table |
| `real_token_mask` | marks real word pieces: attended and with a non-empty character offset, which drops `[CLS]`/`[SEP]`/`[PAD]` |
| `span_to_token_positions` | the token positions whose character range overlaps the homograph's span |
| `mask_span` | replaces the span with `[MASK]` and returns the new text plus the mask's span |
| `to_numpy` | torch tensor / list → numpy, without importing torch |

### `probes.py`: everything statistical
| function | what it does |
|---|---|
| `make_splits` | outer/inner folds: `StratifiedGroupKFold`, `GroupKFold`, or (diagnostic only) ungrouped `StratifiedKFold`. Drops folds whose training part has one class. |
| `assert_groups_disjoint` / `GroupLeakError` | raises an error if an article appears in train and test, or in two test folds. It runs on every grouped split. |
| `scale_features` | `global` (default), `zscore` or `none`, fit on the training fold only |
| `rowspace_reduce` | exact speed-up when n < d: fits in the row space of the training data (representer theorem) |
| `fit_predict` | one outer fold: scale → reduce → `LogisticRegressionCV` with the C grid chosen by inner grouped CV → scores on the test fold |
| `evaluate` | full nested CV for one word × representation. Returns the mean/SD of balanced accuracy and AUC over folds, plus the median chosen C. |
| `control_labels` | one random label per article, with the label-1 share matched to the real sense share by a greedy fill over a random article order |
| `run_probe` | `evaluate` on the real labels, then on `n_repeats` control labelings (grouped, plus the optional ungrouped diagnostic), and computes selectivity |
| `balanced_subsample`, `run_balanced` | the 50/50 downsampled rerun, averaged over repeats |
| `sample_pairs` (+ `_pairs_within`, `_pairs_between`, `_take`) | fixed-seed pair sampling: cap per sense, equal same/different pairs, same-sense pairs split evenly between the two senses, no same-article pairs |
| `pair_features` | `[|z1 − z2|, z1 ⊙ z2]` |
| `pair_loho_one` | trains on all words but one (C by leave-words-out inner CV) and tests on the held-out word |

### Scripts
| file | functions | role |
|---|---|---|
| `01_encode.py` | `import_cosmos`, `encode_pass`, `batch_invariance_check`, `_wrapper_positions`, `main` | Encodes full and `[MASK]`-ablated text in length-sorted batches. Computes the homograph-token and mean-pooled BERT vectors. Cross-checks token positions against `cm.token_index`. Logs and excludes unlocatable rows. |
| `02_features.py` | `uncentered_pca`, `main` | SVD of the uncentered 12,288-d latents (via the N×N Gram matrix when N < D). Sign-fixes the basis, projects the full and ablated latents, and writes `features.json`. |
| `03_probe_clean.py` | `load_representations`, `_word_job`, `_balanced_job`, `_pair_job`, `main` | Builds the job lists and runs them in parallel with joblib (per-word, slots, 50/50, pair probe). Writes all CSVs and the ablation gap, and prints a summary. |
| `04_figures.py` | `grouped_hbars`, `fig1`, `fig2`, `fig3`, `bootstrap_ci`, `latex_table`, `main` | Figures 1–3 as PDF and the bootstrap-CI LaTeX table (resampling words) |

### `tests/`
| file | what it checks |
|---|---|
| `stub_cosmos.py` | stand-in wrapper: a real fast BERT tokenizer (bert-base-cased if available, otherwise a locally trained cased WordPiece) and deterministic fake states |
| `test_encode.py` | span → token cases (split words, punctuation, start/end of text), `[MASK]` = exactly one token, real-token mask, and a full run of `01` with one truncated row excluded |
| `test_pipeline.py` | synthetic data with planted signal → `02`–`04`. Signal recovered, null words and control at chance, no article in two folds, slot localisation, PCA properties, pair balance. |

## Things to know

* **What "N" means.** The arrays have one row per *kept* sentence, in the order of `meta.csv`.
  `meta.csv:row_idx` points back to the JSONL line order. Excluded rows and the reason for
  each are in `excluded_rows.csv`.

* **CV splitter.** By default the outer CV is `StratifiedGroupKFold`. It is a GroupKFold that
  also balances the two senses across folds, which matters at 13:1 imbalance. A fold with
  only one sense in its test split would make balanced accuracy and AUC meaningless.
  `cv.splitter: group` switches to plain `GroupKFold`. Every split is checked for article
  overlap, and the check raises an error if it finds any.

* **Control task under grouped CV.** Control labels are random per article, and test articles
  are never seen in training. So under grouped CV the control *must* land near chance for any
  representation, and selectivity ≈ real − 0.5. The control does catch bugs and leakage, but
  it says little about probe capacity. The extra column `control_ungrouped_bacc` scores the
  same control labels with ordinary stratified CV, where test sentences share articles with
  training sentences. A high value there means the representation encodes article identity
  well enough to memorise article-level labels. That is exactly what article-grouped CV
  protects the real probe against. It is worth reporting next to selectivity.

* **Row-space reduction.** When a word has fewer training sentences than feature
  dimensions (n < d), the probe is fit in the row space of the training data (thin SVD).
  For L2 logistic regression this is exact (representer theorem): same predictions and same
  chosen C, just faster. `probes.rowspace_reduce` gives the argument.
  
* **Uncentered PCA.** `pca_basis.npy` is (12288, 256) with orthonormal columns. The
  features are `X @ V` with no mean subtracted. PC1 is ≈ the mean latent direction.
  The ablated latents are projected onto the *same* basis.
* **Slots.** The 16 slot features are `latents[:, s, :]`. `features.json` points 03 there
  rather than saving a second 200 MB copy.
* **Feature scaling (`cv.scaling`).** Probe features are not z-scored by default. On each
  training fold every dimension is centred, and then all dimensions are divided by one
  overall RMS (`global`). Per-dimension z-scoring *whitens* PCA features: it inflates the
  ~190 low-variance components to the same scale as the leading ones, so the L2 penalty
  stops favouring high-variance directions. On the synthetic test it cut COSMOS recovery
  from 0.82 to 0.68 balanced accuracy on identical data. Switch to `zscore` if you want to
  report that comparison. The difference may also matter for BERT, which has a few
  very-high-magnitude dimensions.
* **C grid.** The C grid applies after scaling. Values above 10 are effectively
  unregularised here, and they made lbfgs crawl on near-separable folds.
* **Pair probe.** Each word has equal numbers of same-sense and different-sense pairs. The
  same-sense pairs are split evenly between the two senses where possible. Pairs never come
  from one article. Sentences are capped at 150 per sense. The sampled pairs are saved to
  `1a_pairs.csv`. C is chosen by leave-words-out CV on the training words only.

## Runtime (≈8,000 sentences, 30 homographs, CPU)

Measured on a 2-core cloud machine using synthetic data of the real shape:
`02` took 2.7 min and `03` took 16 min, of which the slot probes and the pair probe are about
half. `03` parallelises over words (`runtime.n_jobs: -1`), so on a typical 8–10-core laptop
expect `03` to take roughly 4–8 min. `04` takes a few seconds.

`01` could not be timed without the weights. It runs two full encoder passes (full +
ablated) over 8,000 short sentences. Expect tens of minutes on a laptop CPU and a few
minutes on MPS or CUDA. It prints progress with an ETA. Peak memory is about 1–2 GB.

Costly knobs if you need them: `control.n_repeats`, `control.ungrouped_diagnostic`,
`representations.slot_control`, `balanced_check.n_repeats`, `pair_probe.pairs_per_type`.

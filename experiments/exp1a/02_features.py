"""02 - Uncentered PCA of the flattened COSMOS latents + feature manifest.

Let X be the (N, 12288) matrix of flattened full-sentence latents. We take the thin SVD
X = U S V^T WITHOUT subtracting the mean, keep the top-k right singular vectors
V_k (12288, k, orthonormal columns), and project with no mean subtraction:

    features = X @ V_k        (and X_ablated @ V_k with the SAME basis)

So V_k spans the best rank-k subspace for the uncentered second moment X^T X / N,
which is what the later noise experiment needs. No labels are used.

Outputs (results/):
  pca_basis.npy             (12288, k) float32, orthonormal columns
  pca_singular_values.npy   (k,)
  pca_full.npy              (N, k) float32
  pca_ablated.npy           (N, k) float32
  features.json             manifest: representation name -> file (+ slot index)

The 16 per-slot features are the slices latents[:, s, :] (768-dim each, no PCA). They
are not copied to a second 200 MB file; features.json points 03 at latents.npy + slot.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np

from common import load_config, results_path


def uncentered_pca(X: np.ndarray, k: int, method: str = "exact", seed: int = 0):
    """Top-k right singular vectors of X (no centering). Returns (V_k, s_k, total_sq_norm).
    Signs are fixed so each basis vector's largest-|.| entry is positive (reproducible)."""
    X = np.asarray(X, np.float32)
    if method == "exact":
        # thin SVD via the smaller Gram matrix is cheaper when N < D; do it in float64
        N, D = X.shape
        if N <= D:
            G = (X @ X.T).astype(np.float64)                              # (N, N) Gram
            evals, U = np.linalg.eigh(G)
            top = np.argsort(evals)[::-1][:k]
            s = np.sqrt(np.clip(evals[top], 0, None))
            V = (X.T @ U[:, top].astype(np.float32)).astype(np.float64) / np.where(s > 0, s, 1)
            V, _ = np.linalg.qr(V)                                        # remove round-off
            s = np.linalg.norm((X @ V.astype(np.float32)).astype(np.float64), axis=0)
            o = np.argsort(s)[::-1]
            V, s = V[:, o], s[o]
        else:
            _, s, Vt = np.linalg.svd(X.astype(np.float64), full_matrices=False)
            V, s = Vt[:k].T, s[:k]
    elif method == "randomized":
        from sklearn.utils.extmath import randomized_svd
        _, s, Vt = randomized_svd(X, n_components=k, n_iter=7, random_state=seed)
        V = Vt.T
    else:
        raise ValueError(method)
    flip = np.sign(V[np.abs(V).argmax(0), np.arange(V.shape[1])])
    V = V * np.where(flip == 0, 1, flip)
    total = float(np.einsum("ij,ij->", X, X, dtype=np.float64))
    return V.astype(np.float32), s.astype(np.float64), total


def main():
    cfg = load_config()
    k = int(cfg["features"]["pca_dim"])
    t0 = time.time()
    lat = np.load(results_path(cfg, "latents.npy"))
    lat_abl = np.load(results_path(cfg, "latents_ablated.npy"))
    N, S, D = lat.shape
    print(f"latents {lat.shape}, ablated {lat_abl.shape}")
    X = lat.reshape(N, S * D).astype(np.float32)
    Xa = lat_abl.reshape(N, S * D).astype(np.float32)

    V, s, total = uncentered_pca(X, k, cfg["features"]["svd_method"], cfg["seed"])
    ortho_err = float(np.abs(V.T @ V - np.eye(k)).max())
    explained = float((s ** 2).sum() / total)
    print(f"Uncentered PCA to {k} dims in {time.time() - t0:.0f}s: "
          f"captures {explained:.1%} of sum ||x||^2; max |V^T V - I| = {ortho_err:.1e}")
    mean_dir = X.mean(0) / np.linalg.norm(X.mean(0))
    print(f"  |cos(PC1, mean latent)| = {abs(float(V[:, 0] @ mean_dir)):.3f} "
          "(near 1 when the mean is large, as expected without centering)")

    np.save(results_path(cfg, "pca_basis.npy"), V)
    np.save(results_path(cfg, "pca_singular_values.npy"), s)
    np.save(results_path(cfg, "pca_full.npy"), (X @ V).astype(np.float32))
    np.save(results_path(cfg, "pca_ablated.npy"), (Xa @ V).astype(np.float32))

    manifest = {
        "cosmos_full": {"file": "pca_full.npy"},
        "cosmos_ablated": {"file": "pca_ablated.npy"},
        "bert_token": {"file": "bert_token.npy"},
        "bert_mean": {"file": "bert_mean.npy"},
        "bert_mean_ablated": {"file": "bert_mean_ablated.npy"},
        **{f"slot_{i + 1:02d}": {"file": "latents.npy", "slot": i} for i in range(S)},
        "_pca": {"dim": k, "uncentered": True, "explained_sq_norm": explained,
                 "basis_shape": list(V.shape), "method": cfg["features"]["svd_method"]},
    }
    with open(results_path(cfg, "features.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved pca_basis.npy {V.shape}, pca_full.npy, pca_ablated.npy, features.json "
          f"({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()

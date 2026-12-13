# SPDX-License-Identifier: GPL-3.0-or-later
"""Quantisation helpers for the SOG encoder (pure numpy).

Blender's bundled numpy is built without an optimised BLAS, so everything here
avoids large matrix products: 1-D codebooks use sorted Lloyd iterations and the
SH palette uses tree-structured vector quantisation with local refinement.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- 1-D codebooks

def kmeans1d(values: np.ndarray, k: int = 256, iterations: int = 24,
             max_samples: int = 2_000_000, seed: int = 0) -> np.ndarray:
    """Lloyd k-means on scalars. Returns ``k`` sorted centroids (float32)."""
    v = np.asarray(values, np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.zeros(k, np.float32)
    if v.size > max_samples:
        v = np.random.default_rng(seed).choice(v, max_samples, replace=False)
    v.sort()
    uniq = np.unique(v)
    if uniq.size <= k:
        out = np.empty(k, np.float64)
        out[: uniq.size] = uniq
        out[uniq.size:] = uniq[-1]
        return out.astype(np.float32)

    # quantile initialisation
    c = v[((np.arange(k) + 0.5) / k * (v.size - 1)).astype(np.int64)]
    csum = np.concatenate([[0.0], np.cumsum(v)])
    for _ in range(iterations):
        c = np.unique(c)
        if c.size < k:  # re-seed collapsed centroids inside the widest gaps
            extra = k - c.size
            gaps = np.argsort(np.diff(c))[::-1][:extra]
            c = np.sort(np.concatenate([c, (c[gaps] + c[gaps + 1]) * 0.5]))
            if c.size < k:
                c = np.concatenate([c, np.full(k - c.size, c[-1])])
        mids = (c[1:] + c[:-1]) * 0.5
        bounds = np.concatenate([[0], np.searchsorted(v, mids), [v.size]])
        cnt = np.diff(bounds)
        sums = csum[bounds[1:]] - csum[bounds[:-1]]
        new = np.where(cnt > 0, sums / np.maximum(cnt, 1), c)
        if np.allclose(new, c, rtol=0, atol=1e-9):
            c = new
            break
        c = new
    return np.sort(c).astype(np.float32)


def quantize_to_codebook(values: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    """Index of the nearest codebook entry for every value (codebook sorted)."""
    cb = np.asarray(codebook, np.float64)
    mids = (cb[1:] + cb[:-1]) * 0.5
    idx = np.searchsorted(mids, np.asarray(values, np.float64))
    return idx.astype(np.uint8 if cb.size <= 256 else np.int32)


# --------------------------------------------------------------------------- ordering

def _spread_bits_10(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.uint64) & 0x3FF
    v = (v | (v << 16)) & 0x030000FF
    v = (v | (v << 8)) & 0x0300F00F
    v = (v | (v << 4)) & 0x030C30C3
    v = (v | (v << 2)) & 0x09249249
    return v


def morton_order(position: np.ndarray) -> np.ndarray:
    """Permutation sorting points along a 30-bit Morton (Z-order) curve."""
    p = np.asarray(position, np.float64)
    lo, hi = p.min(axis=0), p.max(axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    q = np.clip(((p - lo) / span) * 1023.0, 0, 1023).astype(np.uint64)
    code = _spread_bits_10(q[:, 0]) | (_spread_bits_10(q[:, 1]) << 1) | (_spread_bits_10(q[:, 2]) << 2)
    return np.argsort(code, kind="stable")


# --------------------------------------------------------------------------- vector palette

def _group_sums(x: np.ndarray, labels: np.ndarray, m: int):
    """Per-label sums of the rows of ``x`` and counts (via sort + reduceat)."""
    order = np.argsort(labels, kind="stable")
    sl = labels[order]
    counts = np.bincount(sl, minlength=m)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    sums = np.zeros((m,) + x.shape[1:], np.float64)
    nonempty = counts > 0
    if nonempty.any():
        red = np.add.reduceat(x[order].astype(np.float64), starts[nonempty], axis=0)
        sums[nonempty] = red
    return sums, counts


def _build_tree(x: np.ndarray, levels: int, power_iters: int = 4, seed: int = 0):
    """Principal-axis binary splitting. Returns (centers, normals) per level."""
    n, d = x.shape
    labels = np.zeros(n, np.int64)
    rng = np.random.default_rng(seed)
    centers, normals = [], []
    for level in range(levels):
        m = 1 << level
        sums, cnt = _group_sums(x, labels, m)
        mu = (sums / np.maximum(cnt, 1)[:, None]).astype(np.float32)
        xc = x - mu[labels]
        # initial direction: axis of largest variance per cluster (+ jitter)
        var, _ = _group_sums(xc * xc, labels, m)
        v = np.zeros((m, d), np.float32)
        v[np.arange(m), np.argmax(var, axis=1)] = 1.0
        v += rng.normal(0, 1e-3, v.shape).astype(np.float32)
        for _ in range(power_iters):
            p = np.einsum("ij,ij->i", xc, v[labels])
            s, _ = _group_sums(xc * p[:, None], labels, m)
            norm = np.linalg.norm(s, axis=1, keepdims=True)
            v = np.where(norm > 1e-20, s / np.maximum(norm, 1e-30), v).astype(np.float32)
        p = np.einsum("ij,ij->i", xc, v[labels])
        labels = labels * 2 + (p > 0)
        centers.append(mu)
        normals.append(v)
        del xc
    return centers, normals


def _route(x: np.ndarray, centers, normals, chunk: int = 262_144) -> np.ndarray:
    labels = np.zeros(x.shape[0], np.int64)
    for s in range(0, x.shape[0], chunk):
        xs = x[s:s + chunk]
        lab = np.zeros(xs.shape[0], np.int64)
        for mu, v in zip(centers, normals):
            p = np.einsum("ij,ij->i", xs - mu[lab], v[lab])
            lab = lab * 2 + (p > 0)
        labels[s:s + chunk] = lab
    return labels


def build_palette(x: np.ndarray, size: int, refine_iterations: int = 3, group: int = 16,
                  train_samples: int = 262_144, seed: int = 0, progress=None):
    """Vector-quantise rows of ``x`` into a palette of ``size`` entries (power of two).

    Returns ``(palette (size, d) float32, labels (n,) int64)``.
    """
    x = np.ascontiguousarray(x, np.float32)
    n, d = x.shape
    size = 1 << int(round(np.log2(max(2, size))))
    levels = int(np.log2(size))
    rng = np.random.default_rng(seed)
    train = x if n <= train_samples else x[rng.choice(n, train_samples, replace=False)]

    centers, normals = _build_tree(train, levels, seed=seed)
    if progress:
        progress(0.3)
    labels = _route(x, centers, normals)
    sums, cnt = _group_sums(x, labels, size)
    palette = (sums / np.maximum(cnt, 1)[:, None]).astype(np.float32)
    if progress:
        progress(0.45)

    # local Lloyd refinement: each point may move to any leaf within its subtree of ``group``
    group = min(group, size)
    offsets = np.arange(group)
    chunk = max(1024, 33_554_432 // (group * d))  # keep temporaries around 128 MB
    for it in range(refine_iterations):
        for s in range(0, n, chunk):
            xs = x[s:s + chunk]
            base = (labels[s:s + chunk] // group) * group
            cand = base[:, None] + offsets[None, :]
            diff = palette[cand] - xs[:, None, :]
            dist = np.einsum("ijk,ijk->ij", diff, diff)
            labels[s:s + chunk] = cand[np.arange(cand.shape[0]), np.argmin(dist, axis=1)]
        sums, cnt = _group_sums(x, labels, size)
        palette = np.where(cnt[:, None] > 0, sums / np.maximum(cnt, 1)[:, None], palette).astype(np.float32)
        if progress:
            progress(0.45 + 0.55 * (it + 1) / refine_iterations)
    return palette, labels

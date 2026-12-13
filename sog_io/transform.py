# SPDX-License-Identifier: GPL-3.0-or-later
"""Apply an affine 4x4 transform to Gaussian splats, including SH rotation (pure numpy)."""
from __future__ import annotations

import numpy as np

from .splat_data import COEFFS_FOR_BANDS, SplatData

# Real SH basis (3DGS / gsplat ordering and constants), bands 1..3
_C1 = 0.4886025119029199
_C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
       -1.0925484305920792, 0.5462742152960396)
_C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
       -0.4570457994644658, 1.445305721320277, -0.5900435899266435)


def sh_basis(d: np.ndarray, bands: int) -> np.ndarray:
    """Evaluate the higher-order SH basis (without DC) for unit directions ``d`` (N, 3)."""
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    out = []
    if bands >= 1:
        out += [-_C1 * y, _C1 * z, -_C1 * x]
    if bands >= 2:
        xx, yy, zz = x * x, y * y, z * z
        out += [_C2[0] * x * y, _C2[1] * y * z, _C2[2] * (2 * zz - xx - yy),
                _C2[3] * x * z, _C2[4] * (xx - yy)]
    if bands >= 3:
        out += [_C3[0] * y * (3 * xx - yy), _C3[1] * x * y * z, _C3[2] * y * (4 * zz - xx - yy),
                _C3[3] * z * (2 * zz - 3 * xx - 3 * yy), _C3[4] * x * (4 * zz - xx - yy),
                _C3[5] * z * (xx - yy), _C3[6] * x * (xx - 3 * yy)]
    return np.stack(out, axis=1)


def sh_rotation_matrix(rot: np.ndarray, bands: int) -> np.ndarray:
    """Matrix D (k x k) so that rotated coefficients are ``D @ c`` for orthogonal ``rot``.

    Solved per band by least squares on sample directions: Y(R d) = D Y(d).
    """
    k = COEFFS_FOR_BANDS[bands]
    D = np.zeros((k, k))
    rng = np.random.default_rng(1234)
    d = rng.normal(size=(256, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    A = sh_basis(d, bands)
    B = sh_basis(d @ rot.T, bands)
    start = 0
    for band in range(1, bands + 1):
        m = 2 * band + 1
        sl = slice(start, start + m)
        Dt, *_ = np.linalg.lstsq(A[:, sl], B[:, sl], rcond=None)
        D[sl, sl] = Dt.T
        start += m
    return D


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-30)
    w, x, y, z = q.T
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], axis=1).reshape(-1, 3, 3)


def _mat_to_quat(m: np.ndarray) -> np.ndarray:
    """Rotation matrices (N, 3, 3) -> quaternions (w, x, y, z), numerically stable branches."""
    n = m.shape[0]
    q = np.empty((n, 4))
    tr = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    c0 = tr > 0
    c1 = ~c0 & (m[:, 0, 0] > m[:, 1, 1]) & (m[:, 0, 0] > m[:, 2, 2])
    c2 = ~c0 & ~c1 & (m[:, 1, 1] > m[:, 2, 2])
    c3 = ~c0 & ~c1 & ~c2
    s = np.sqrt(np.maximum(tr[c0] + 1.0, 1e-30)) * 2
    q[c0] = np.stack([0.25 * s, (m[c0, 2, 1] - m[c0, 1, 2]) / s,
                      (m[c0, 0, 2] - m[c0, 2, 0]) / s, (m[c0, 1, 0] - m[c0, 0, 1]) / s], 1)
    s = np.sqrt(np.maximum(1.0 + m[c1, 0, 0] - m[c1, 1, 1] - m[c1, 2, 2], 1e-30)) * 2
    q[c1] = np.stack([(m[c1, 2, 1] - m[c1, 1, 2]) / s, 0.25 * s,
                      (m[c1, 0, 1] + m[c1, 1, 0]) / s, (m[c1, 0, 2] + m[c1, 2, 0]) / s], 1)
    s = np.sqrt(np.maximum(1.0 + m[c2, 1, 1] - m[c2, 0, 0] - m[c2, 2, 2], 1e-30)) * 2
    q[c2] = np.stack([(m[c2, 0, 2] - m[c2, 2, 0]) / s, (m[c2, 0, 1] + m[c2, 1, 0]) / s,
                      0.25 * s, (m[c2, 1, 2] + m[c2, 2, 1]) / s], 1)
    s = np.sqrt(np.maximum(1.0 + m[c3, 2, 2] - m[c3, 0, 0] - m[c3, 1, 1], 1e-30)) * 2
    q[c3] = np.stack([(m[c3, 1, 0] - m[c3, 0, 1]) / s, (m[c3, 0, 2] + m[c3, 2, 0]) / s,
                      (m[c3, 1, 2] + m[c3, 2, 1]) / s, 0.25 * s], 1)
    return q


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def is_identity(matrix, tol: float = 1e-6) -> bool:
    return bool(np.allclose(np.asarray(matrix, np.float64), np.eye(4), atol=tol))


def apply_matrix(data: SplatData, matrix, chunk: int = 524_288) -> SplatData:
    """Return ``data`` transformed by the 4x4 ``matrix`` (positions, shapes and SH)."""
    M = np.asarray(matrix, np.float64)
    if is_identity(M):
        return data
    L, t = M[:3, :3], M[:3, 3]
    n = data.count

    position = (data.position.astype(np.float64) @ L.T + t).astype(np.float32)

    # polar decomposition L = U P  (U orthogonal, P symmetric positive)
    W, S, Vt = np.linalg.svd(L)
    U = W @ Vt
    similarity = np.allclose(S, S[0], rtol=1e-5) and np.linalg.det(U) > 0

    if similarity:   # rotation + uniform scale: exact and cheap
        qr = _mat_to_quat(U[None])[0]
        rotation = _quat_mul(qr[None], data.rotation.astype(np.float64)).astype(np.float32)
        scale = (data.scale.astype(np.float64) * S[0]).astype(np.float32)
    else:            # general linear map: transform covariance and re-decompose
        rotation = np.empty((n, 4), np.float32)
        scale = np.empty((n, 3), np.float32)
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            R = _quat_to_mat(data.rotation[s:e].astype(np.float64))
            A = L[None] @ R * data.scale[s:e, None, :].astype(np.float64)   # L R S
            cov = A @ A.transpose(0, 2, 1)
            evals, evecs = np.linalg.eigh(cov)
            flip = np.linalg.det(evecs) < 0
            evecs[flip, :, 0] *= -1
            rotation[s:e] = _mat_to_quat(evecs)
            scale[s:e] = np.sqrt(np.maximum(evals, 0.0))

    sh = data.sh
    if sh is not None and not np.allclose(U, np.eye(3), atol=1e-7):
        D = sh_rotation_matrix(U, data.sh_bands)
        sh = np.einsum("ij,njc->nic", D, sh.astype(np.float64)).astype(np.float32)

    return SplatData(position, scale, rotation, data.dc, data.opacity, sh, data.model,
                     list(data.warnings))

"""Codec tests that run outside Blender (system Python with numpy + Pillow).

    python tests/test_codec.py [path/to/SampleFiles]

Uses Pillow for WebP so the pure-numpy codec can be tested without bpy.
"""
from __future__ import annotations

import io
import os
import sys
import tempfile
import time

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from sog_io import ply_codec, sog_codec, transform  # noqa: E402
from sog_io.splat_data import SH_C0, SplatData  # noqa: E402


def read_webp(blob: bytes, name: str = "") -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(blob)).convert("RGBA"))


def encode_webp(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "WEBP", lossless=True, exact=True, quality=100, method=4)
    return buf.getvalue()


def quat_angle_deg(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(a * b, axis=1)), 0, 1)))


def errors(ref: SplatData, got: SplatData, match: np.ndarray | None = None) -> dict:
    """Error statistics of ``got`` against ``ref`` (match: index into ref for each got row)."""
    r = ref if match is None else ref.take(match)
    out = {
        "pos_max": float(np.abs(got.position - r.position).max()),
        "scale_rel_median": float(np.median(np.abs(got.scale - r.scale) / np.maximum(r.scale, 1e-12))),
        "rot_deg_rms": float(np.sqrt(np.mean(quat_angle_deg(got.rotation, r.rotation) ** 2))),
        "color_max": float(np.abs(got.dc - r.dc).max() * SH_C0),
        "opacity_max": float(np.abs(got.opacity - r.opacity).max()),
    }
    if got.sh is not None and r.sh is not None:
        k = min(got.sh.shape[1], r.sh.shape[1])
        out["sh_rmse"] = float(np.sqrt(np.mean((got.sh[:, :k] - r.sh[:, :k]) ** 2)))
    return out


def sample_match(ref: SplatData, got: SplatData, samples: int = 5000, window: float = 0.003,
                 seed: int = 0):
    """Nearest-neighbour match of a random sample of ``got`` points into ``ref``.

    Returns (got_subset, ref_index) for the sampled points.
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(got.count, min(samples, got.count), replace=False)
    order = np.argsort(ref.position[:, 0])
    xs = ref.position[order, 0]
    pr = ref.position[order].astype(np.float64)
    match = np.empty(idx.size, np.int64)
    for j, i in enumerate(idx):
        q = got.position[i].astype(np.float64)
        lo, hi = np.searchsorted(xs, [q[0] - window, q[0] + window])
        if hi <= lo:
            lo, hi = max(0, lo - 1), min(len(xs), lo + 1)
        d = np.sum((pr[lo:hi] - q) ** 2, axis=1)
        match[j] = order[lo + int(np.argmin(d))]
    return got.take(idx), match


def compare(ref: SplatData, got: SplatData) -> dict:
    sub, match = sample_match(ref, got)
    return errors(ref, sub, match)


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  {detail}" if detail else ""))
    if not cond:
        check.failed += 1


check.failed = 0


def test_transform():
    rng = np.random.default_rng(0)
    n = 2000
    q = rng.normal(size=(n, 4)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    data = SplatData(rng.normal(size=(n, 3)).astype(np.float32),
                     np.exp(rng.normal(-4, 1, (n, 3))).astype(np.float32), q,
                     rng.normal(size=(n, 3)).astype(np.float32),
                     rng.uniform(size=n).astype(np.float32),
                     rng.normal(0, 0.1, (n, 15, 3)).astype(np.float32))
    ang = 0.7
    c, s = np.cos(ang), np.sin(ang)
    M = np.array([[c, -s, 0, 1], [s, c, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1.0]])
    M[:3, :3] *= 2.0
    t = transform.apply_matrix(data, M)
    back = transform.apply_matrix(t, np.linalg.inv(M))
    e = errors(data, back)
    check("transform round trip (similarity)", e["pos_max"] < 1e-4 and e["rot_deg_rms"] < 0.05
          and e["sh_rmse"] < 1e-5, str(e))

    # view-dependent colour must be preserved: f'(R d) == f(d)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    R = M[:3, :3] / 2.0
    before = np.einsum("nk,nkc->nc", transform.sh_basis(d, 3), data.sh)
    after = np.einsum("nk,nkc->nc", transform.sh_basis(d @ R.T, 3), t.sh)
    check("SH rotation preserves radiance", np.abs(before - after).max() < 1e-4,
          f"max err {np.abs(before - after).max():.2e}")

    # non-uniform scale: covariance must equal L Sigma L^T
    L = np.diag([1.0, 3.0, 0.5]) @ M[:3, :3]
    Ms = np.eye(4)
    Ms[:3, :3] = L
    ts = transform.apply_matrix(data, Ms)
    R0 = transform._quat_to_mat(data.rotation.astype(np.float64))
    S0 = data.scale.astype(np.float64)
    cov_ref = L @ (R0 * S0[:, None, :] ** 2) @ R0.transpose(0, 2, 1) @ L.T
    R1 = transform._quat_to_mat(ts.rotation.astype(np.float64))
    cov = (R1 * ts.scale.astype(np.float64)[:, None, :] ** 2) @ R1.transpose(0, 2, 1)
    rel = np.abs(cov - cov_ref).max() / np.abs(cov_ref).max()
    check("non-uniform scale covariance", rel < 1e-4, f"rel err {rel:.2e}")


def test_version_matches_manifest():
    import tomllib
    import sog_io
    with open(os.path.join(ROOT, "sog_io", "blender_manifest.toml"), "rb") as f:
        manifest = tomllib.load(f)
    check("VERSION matches manifest", sog_io.VERSION == manifest["version"],
          f"{sog_io.VERSION} vs {manifest['version']}")


def main(sample_dir):
    test_version_matches_manifest()
    test_transform()
    ply_path = os.path.join(sample_dir, "Puma-Taiga_crop.ply")
    v2_path = os.path.join(sample_dir, "Puma-Taiga_cropV2.sog")
    v3_path = os.path.join(sample_dir, "Puma-Taiga_cropV3.sog")
    if not os.path.exists(ply_path):
        print("Sample files not found, skipping file tests")
        return

    t = time.perf_counter()
    ref = ply_codec.read_ply(ply_path)
    print(f"read PLY: {ref.count:,} splats, bands {ref.sh_bands}, {time.perf_counter() - t:.1f} s")

    for path in (v2_path, v3_path):
        t = time.perf_counter()
        d = sog_codec.read_sog(path, read_webp)
        e = compare(ref, d)
        print(f"decode {os.path.basename(path)} ({time.perf_counter() - t:.1f} s): {e}")
        check(f"decode {os.path.basename(path)} close to PLY",
              e["pos_max"] < 2e-3 and e["rot_deg_rms"] < 1.5 and e["color_max"] < 0.05)

    with tempfile.TemporaryDirectory() as tmp:
        # PLY round trip is exact (up to float32 logit/log round off)
        p = os.path.join(tmp, "rt.ply")
        ply_codec.write_ply(p, ref)
        e = errors(ref, ply_codec.read_ply(p))
        check("PLY write/read round trip", e["pos_max"] == 0 and e["opacity_max"] < 1e-5
              and e["sh_rmse"] == 0, str(e))

        for version in (3, 2):
            p = os.path.join(tmp, f"rt_v{version}.sog")
            t = time.perf_counter()
            meta = sog_codec.write_sog(p, ref, encode_webp, version=version, palette_size=16384)
            dt = time.perf_counter() - t
            got = sog_codec.read_sog(p, read_webp)
            e = compare(ref, got)
            print(f"encode v{version}: {dt:.1f} s, {os.path.getsize(p) / 1e6:.1f} MB, "
                  f"palette {meta['shN']['count']}: {e}")
            check(f"SOG v{version} encode/decode quality",
                  e["pos_max"] < 2e-3 and e["rot_deg_rms"] < 1.5 and e["color_max"] < 0.05
                  and e["sh_rmse"] < 0.05)

    # reference: how close is PlayCanvas' own v3 encoding (same palette metric)
    d3 = sog_codec.read_sog(v3_path, read_webp)
    print("PlayCanvas v3 file vs PLY:", compare(ref, d3))
    print("FAILED" if check.failed else "ALL PASSED", f"({check.failed} failures)")
    sys.exit(1 if check.failed else 0)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "SampleFiles"))

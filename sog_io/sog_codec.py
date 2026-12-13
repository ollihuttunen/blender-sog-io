# SPDX-License-Identifier: GPL-3.0-or-later
"""SOG (Spatially Ordered Gaussians) reader / writer, versions 2 and 3.

Implemented from the public PlayCanvas specification:
https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog/

The codec is independent of Blender: images are passed in and out through
callbacks working on ``uint8`` arrays of shape (H, W, 4) with a top-left origin.
"""
from __future__ import annotations

import json
import math
import os
import zipfile
from typing import Callable

import numpy as np

from . import quantize
from .splat_data import COEFFS_FOR_BANDS, SplatData

SUPPORTED_VERSIONS = (2, 3)
MAX_BANDS_V2 = 3
MAX_PALETTE_V2 = 65536

ReadImage = Callable[[str], np.ndarray]
WriteImage = Callable[[str, np.ndarray], None]


class SogError(Exception):
    pass


# --------------------------------------------------------------------------- containers

class SogReader:
    """Gives access to meta.json and image bytes of a bundled .sog or an unbundled folder."""

    def __init__(self, path: str):
        self.path = path
        self._zip = None
        if path.lower().endswith(".json"):
            self._dir = os.path.dirname(path)
            with open(path, "rb") as f:
                self.meta = json.loads(f.read().decode("utf-8"))
        else:
            try:
                self._zip = zipfile.ZipFile(path)
            except zipfile.BadZipFile as e:
                raise SogError(f"Not a valid .sog (zip) file: {path}") from e
            names = self._zip.namelist()
            meta_name = "meta.json" if "meta.json" in names else next(
                (n for n in names if n.endswith("/meta.json")), None)
            if meta_name is None:
                raise SogError("meta.json not found inside the .sog file")
            self._prefix = meta_name[: -len("meta.json")]
            self.meta = json.loads(self._zip.read(meta_name).decode("utf-8"))
        if "lods" in self.meta or "tree" in self.meta:
            raise SogError("Streamed / LOD SOG (lod-meta.json) is not supported yet")

    def read_bytes(self, name: str) -> bytes:
        if self._zip is not None:
            return self._zip.read(self._prefix + name)
        with open(os.path.join(self._dir, name), "rb") as f:
            return f.read()

    def close(self):
        if self._zip is not None:
            self._zip.close()


def image_size(count: int) -> tuple[int, int]:
    """Texture size used by SplatTransform: width and height are multiples of 4."""
    w = max(4, int(math.ceil(math.sqrt(max(count, 1)) / 4.0)) * 4)
    h = max(4, int(math.ceil(count / w / 4.0)) * 4)
    return w, h


# --------------------------------------------------------------------------- decoding

def _pixels(img: np.ndarray, count: int, name: str) -> np.ndarray:
    flat = img.reshape(-1, img.shape[-1])
    if flat.shape[0] < count:
        raise SogError(f"{name}: image has {flat.shape[0]} pixels, need {count}")
    return flat[:count]


def decode(meta: dict, read_image: ReadImage, *, clamp_opacity: bool = True,
           max_bands: int = 4) -> SplatData:
    """Decode SOG data into :class:`SplatData`."""
    version = meta.get("version")
    if version not in SUPPORTED_VERSIONS:
        raise SogError(f"Unsupported SOG version: {version!r} (supported: 2 and 3)")
    n = int(meta["count"])
    warnings = []

    # positions ------------------------------------------------------------
    fl, fu = meta["means"]["files"][:2]
    lo = _pixels(read_image(fl), n, fl)[:, :3].astype(np.uint32)
    hi = _pixels(read_image(fu), n, fu)[:, :3].astype(np.uint32)
    q = ((hi << 8) | lo).astype(np.float64) / 65535.0
    mins = np.asarray(meta["means"]["mins"], np.float64)
    maxs = np.asarray(meta["means"]["maxs"], np.float64)
    v = mins + (maxs - mins) * q
    position = (np.sign(v) * np.expm1(np.abs(v))).astype(np.float32)
    del lo, hi, q, v

    # scales ----------------------------------------------------------------
    f = meta["scales"]["files"][0]
    cb = np.asarray(meta["scales"]["codebook"], np.float32)
    scale = np.exp(cb[_pixels(read_image(f), n, f)[:, :3]])

    # rotations -------------------------------------------------------------
    f = meta["quats"]["files"][0]
    qi = _pixels(read_image(f), n, f).astype(np.float32)
    if version == 2:
        comps = (qi[:, :3] / 255.0 - 0.5) * (2.0 / math.sqrt(2.0))
        largest = np.sqrt(np.clip(1.0 - np.sum(comps * comps, axis=1), 0.0, None))
        mode = np.clip(qi[:, 3].astype(np.int32) - 252, 0, 3)
        rotation = np.empty((n, 4), np.float32)
        for m in range(4):
            sel = mode == m
            others = [i for i in range(4) if i != m]
            rotation[np.ix_(sel, others)] = comps[sel]
            rotation[sel, m] = largest[sel]
    else:
        p = (qi[:, :3] - 128.0) / 127.0
        r = np.linalg.norm(p, axis=1)
        theta = (math.pi / 2.0) * r
        k = np.where(r > 0, np.sin(theta) / np.where(r > 0, r, 1.0), 0.0)
        rotation = np.column_stack([np.cos(theta), p * k[:, None]]).astype(np.float32)
    del qi

    # colour + opacity -------------------------------------------------------
    f = meta["sh0"]["files"][0]
    s0 = _pixels(read_image(f), n, f)
    cb0 = np.asarray(meta["sh0"]["codebook"], np.float32)
    dc = cb0[s0[:, :3]]
    a = s0[:, 3].astype(np.float32)
    if version == 2:
        opacity = a / 255.0
    else:
        opacity = (a / 204.0) ** 2
        if clamp_opacity and float(opacity.max(initial=0.0)) > 1.0:
            warnings.append("Opacities above 1.0 (SOG v3 'mass' values) were clamped to 1.0")
            opacity = np.minimum(opacity, 1.0)
    opacity = opacity.astype(np.float32)
    del s0

    # higher-order SH --------------------------------------------------------
    sh = None
    shn = meta.get("shN")
    if shn and max_bands > 0:
        bands = int(shn["bands"])
        nc = COEFFS_FOR_BANDS[bands]
        entries = int(shn["count"])
        cbn = np.asarray(shn["codebook"], np.float32)
        fc, fl = shn["files"][:2]
        cent = read_image(fc)
        rows = int(math.ceil(entries / 64.0))
        if cent.shape[0] < rows or cent.shape[1] < 64 * nc:
            raise SogError(f"{fc}: image is {cent.shape[1]}x{cent.shape[0]}, too small for "
                           f"{entries} entries x {nc} coefficients")
        idx = cent[:rows, : 64 * nc, :3].reshape(rows * 64, nc, 3)[:entries]
        palette = cbn[idx]                                     # (entries, nc, 3)
        lab = _pixels(read_image(fl), n, fl).astype(np.int64)
        labels = lab[:, 0] | (lab[:, 1] << 8)
        if version >= 3:
            labels |= lab[:, 2] << 16
        if labels.max(initial=0) >= entries:
            raise SogError("shN label index out of range")
        keep_bands = min(bands, max_bands)
        if keep_bands < bands:
            warnings.append(f"SH band(s) above {keep_bands} were dropped "
                            f"(file has {bands}, Blender renders up to {keep_bands})")
        sh = palette[:, : COEFFS_FOR_BANDS[keep_bands]][labels]

    model = meta.get("model")
    return SplatData(position, scale.astype(np.float32), rotation, dc.astype(np.float32),
                     opacity, sh, model, warnings).validate()


def read_sog(path: str, read_webp: Callable[[bytes, str], np.ndarray], **kwargs) -> SplatData:
    reader = SogReader(path)
    try:
        return decode(reader.meta, lambda name: read_webp(reader.read_bytes(name), name), **kwargs)
    finally:
        reader.close()


# --------------------------------------------------------------------------- encoding

def _to_image(rgba: np.ndarray, width: int, height: int) -> np.ndarray:
    img = np.zeros((width * height, 4), np.uint8)
    img[:, 3] = 255
    img[: rgba.shape[0], : rgba.shape[1]] = rgba
    return img.reshape(height, width, 4)


def _encode_quats_v3(rot: np.ndarray) -> np.ndarray:
    q = rot.astype(np.float64)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-30)
    q[q[:, 0] < 0] *= -1.0
    xyz = q[:, 1:]
    v = np.linalg.norm(xyz, axis=1)
    k = np.where(v > 1e-12, np.arctan2(v, q[:, 0]) / np.maximum(v, 1e-30), 1.0) / (math.pi / 2.0)
    return np.clip(np.rint(xyz * k[:, None] * 127.0 + 128.0), 0, 255).astype(np.uint8)


def _encode_quats_v2(rot: np.ndarray) -> np.ndarray:
    q = rot.astype(np.float64)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-30)
    mode = np.argmax(np.abs(q), axis=1)
    sign = np.sign(q[np.arange(q.shape[0]), mode])
    q *= np.where(sign == 0, 1.0, sign)[:, None]
    out = np.empty((q.shape[0], 4), np.uint8)
    for m in range(4):
        sel = mode == m
        others = [i for i in range(4) if i != m]
        comps = q[np.ix_(sel, others)]
        out[sel, :3] = np.clip(np.rint((comps * (math.sqrt(2.0) / 2.0) + 0.5) * 255.0), 0, 255)
        out[sel, 3] = 252 + m
    return out


def encode(data: SplatData, write_image: WriteImage, *, version: int = 3,
           sh_bands: int | None = None, palette_size: int = 65536,
           generator: str = "blender-sog-io", progress: Callable[[float], None] | None = None) -> dict:
    """Encode ``data`` as SOG. Images are emitted through ``write_image``; returns meta.json dict."""
    if version not in SUPPORTED_VERSIONS:
        raise SogError(f"Cannot write SOG version {version}")
    data.validate()
    n = data.count
    if n == 0:
        raise SogError("Nothing to export: the splat has no points")
    prog = progress or (lambda _f: None)

    bands = data.sh_bands if sh_bands is None else min(sh_bands, 4)
    if version == 2:
        bands = min(bands, MAX_BANDS_V2)
        palette_size = min(palette_size, MAX_PALETTE_V2)
    data = data.with_sh_bands(bands)

    order = quantize.morton_order(data.position)
    data = data.take(order)
    w, h = image_size(n)
    meta: dict = {"version": version, "asset": {"generator": generator}, "count": n}
    if data.model:
        meta["model"] = data.model

    # positions (symmetric log, 16 bit split over two images)
    p = data.position.astype(np.float64)
    lp = np.sign(p) * np.log1p(np.abs(p))
    mins, maxs = lp.min(axis=0), lp.max(axis=0)
    span = np.where(maxs - mins > 0, maxs - mins, 1.0)
    q = np.clip(np.rint((lp - mins) / span * 65535.0), 0, 65535).astype(np.uint32)
    write_image("means_l.webp", _to_image((q & 0xFF).astype(np.uint8), w, h))
    write_image("means_u.webp", _to_image((q >> 8).astype(np.uint8), w, h))
    meta["means"] = {"mins": mins.tolist(), "maxs": maxs.tolist(),
                     "files": ["means_l.webp", "means_u.webp"]}
    del p, lp, q
    prog(0.1)

    # scales (log-domain codebook)
    ls = np.log(np.maximum(data.scale.astype(np.float64), 1e-30))
    cb = quantize.kmeans1d(ls, 256)
    write_image("scales.webp", _to_image(quantize.quantize_to_codebook(ls, cb), w, h))
    meta["scales"] = {"codebook": cb.tolist(), "files": ["scales.webp"]}
    prog(0.2)

    # rotations
    if version == 3:
        write_image("quats.webp", _to_image(_encode_quats_v3(data.rotation), w, h))
    else:
        write_image("quats.webp", _to_image(_encode_quats_v2(data.rotation), w, h))
    meta["quats"] = {"files": ["quats.webp"]}
    prog(0.3)

    # DC colour + opacity
    cb0 = quantize.kmeans1d(data.dc, 256)
    rgba = np.empty((n, 4), np.uint8)
    rgba[:, :3] = quantize.quantize_to_codebook(data.dc, cb0)
    a = np.clip(data.opacity.astype(np.float64), 0.0, None)
    if version == 3:
        rgba[:, 3] = np.minimum(255, np.rint(204.0 * np.sqrt(a)))
    else:
        rgba[:, 3] = np.clip(np.rint(a * 255.0), 0, 255)
    write_image("sh0.webp", _to_image(rgba, w, h))
    meta["sh0"] = {"codebook": cb0.tolist(), "files": ["sh0.webp"]}
    del rgba
    prog(0.4)

    # higher-order SH palette
    if bands > 0:
        nc = COEFFS_FOR_BANDS[bands]
        x = data.sh.reshape(n, nc * 3)
        size = min(palette_size, 1 << int(math.ceil(math.log2(max(2, n)))))
        palette, labels = quantize.build_palette(
            x, size, progress=lambda f: prog(0.4 + 0.5 * f))
        used = np.bincount(labels, minlength=palette.shape[0]) > 0
        remap = np.cumsum(used) - 1                       # drop empty entries
        palette = palette[used]
        labels = remap[labels]
        entries = palette.shape[0]

        cbn = quantize.kmeans1d(palette, 256)
        pidx = quantize.quantize_to_codebook(palette, cbn).reshape(entries, nc, 3)
        rows = int(math.ceil(entries / 64.0))
        cent = np.zeros((rows * 64, nc, 4), np.uint8)
        cent[:, :, 3] = 255
        cent[:entries, :, :3] = pidx
        write_image("shN_centroids.webp", cent.reshape(rows, 64 * nc, 4))

        lab = np.zeros((n, 4), np.uint8)
        lab[:, 0] = labels & 0xFF
        lab[:, 1] = (labels >> 8) & 0xFF
        if version == 3:
            lab[:, 2] = (labels >> 16) & 0xFF
        lab[:, 3] = 255
        write_image("shN_labels.webp", _to_image(lab, w, h))
        meta["shN"] = {"count": int(entries), "bands": bands, "codebook": cbn.tolist(),
                       "files": ["shN_centroids.webp", "shN_labels.webp"]}
    prog(1.0)
    return meta


def write_sog(path: str, data: SplatData, encode_webp: Callable[[np.ndarray], bytes], **kwargs) -> dict:
    """Encode and write a bundled ``.sog`` (zip) or, for a ``.json`` path, an unbundled folder."""
    images: dict[str, bytes] = {}
    meta = encode(data, lambda name, img: images.__setitem__(name, encode_webp(img)), **kwargs)
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    if path.lower().endswith(".json"):
        folder = os.path.dirname(path)
        for name, blob in images.items():
            with open(os.path.join(folder, name), "wb") as f:
                f.write(blob)
        with open(path, "wb") as f:
            f.write(meta_bytes)
    else:
        tmp = path + ".tmp"
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
            for name, blob in images.items():
                z.writestr(name, blob)
            z.writestr("meta.json", meta_bytes)
        os.replace(tmp, path)
    return meta

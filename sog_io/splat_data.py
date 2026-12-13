# SPDX-License-Identifier: GPL-3.0-or-later
"""In-memory Gaussian splat container shared by all codecs (no bpy dependency).

Conventions match Blender 5.3's native Gaussian splat point clouds:

* ``position``  (n, 3) float32, scene units, in the file (3DGS / PLY) frame
* ``scale``     (n, 3) float32, *linear* standard deviations
* ``rotation``  (n, 4) float32 quaternion (w, x, y, z)
* ``dc``        (n, 3) float32 raw SH DC coefficient (colour = 0.5 + SH_C0 * dc)
* ``opacity``   (n,)   float32 linear opacity (after sigmoid)
* ``sh``        (n, k, 3) float32 higher-order SH, k = 3 / 8 / 15 / 24 coefficients
                per colour channel, ordered by band, or ``None``
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SH_C0 = 0.28209479177387814

# number of higher-order coefficients per colour channel for 0..4 bands
COEFFS_FOR_BANDS = (0, 3, 8, 15, 24)


def bands_for_coeffs(k: int) -> int:
    if k not in COEFFS_FOR_BANDS:
        raise ValueError(f"Invalid spherical harmonics coefficient count: {k}")
    return COEFFS_FOR_BANDS.index(k)


@dataclass
class SplatData:
    position: np.ndarray
    scale: np.ndarray
    rotation: np.ndarray
    dc: np.ndarray
    opacity: np.ndarray
    sh: np.ndarray | None = None
    model: str | None = None          # SOG "model": None, "antialiased" or "2dgs"
    warnings: list = field(default_factory=list)

    @property
    def count(self) -> int:
        return int(self.position.shape[0])

    @property
    def sh_bands(self) -> int:
        return 0 if self.sh is None else bands_for_coeffs(self.sh.shape[1])

    def validate(self):
        n = self.count
        for name, shape in (("position", (n, 3)), ("scale", (n, 3)), ("rotation", (n, 4)),
                            ("dc", (n, 3)), ("opacity", (n,))):
            arr = getattr(self, name)
            if arr.shape != shape:
                raise ValueError(f"{name} has shape {arr.shape}, expected {shape}")
        if self.sh is not None and (self.sh.shape[0] != n or self.sh.shape[2] != 3):
            raise ValueError(f"sh has shape {self.sh.shape}")
        return self

    def with_sh_bands(self, bands: int) -> "SplatData":
        """Return a copy truncated or zero-padded to ``bands`` higher-order SH bands."""
        k = COEFFS_FOR_BANDS[bands]
        if bands == 0:
            sh = None
        elif self.sh is None:
            sh = np.zeros((self.count, k, 3), np.float32)
        elif self.sh.shape[1] >= k:
            sh = self.sh[:, :k]
        else:
            sh = np.zeros((self.count, k, 3), np.float32)
            sh[:, : self.sh.shape[1]] = self.sh
        return SplatData(self.position, self.scale, self.rotation, self.dc, self.opacity,
                         sh, self.model, list(self.warnings))

    def take(self, index: np.ndarray) -> "SplatData":
        return SplatData(self.position[index], self.scale[index], self.rotation[index],
                         self.dc[index], self.opacity[index],
                         None if self.sh is None else self.sh[index], self.model,
                         list(self.warnings))

    @staticmethod
    def concatenate(parts: list["SplatData"]) -> "SplatData":
        if len(parts) == 1:
            return parts[0]
        bands = max(p.sh_bands for p in parts)
        parts = [p.with_sh_bands(bands) for p in parts]
        models = {p.model for p in parts}
        cat = lambda name: np.concatenate([getattr(p, name) for p in parts])  # noqa: E731
        return SplatData(cat("position"), cat("scale"), cat("rotation"), cat("dc"),
                         cat("opacity"), None if bands == 0 else cat("sh"),
                         models.pop() if len(models) == 1 else None,
                         [w for p in parts for w in p.warnings])

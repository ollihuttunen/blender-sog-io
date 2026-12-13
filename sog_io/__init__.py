# SPDX-License-Identifier: GPL-3.0-or-later
"""SOG Gaussian Splat I/O for Blender 5.3+.

Import PlayCanvas SOG files (v2, v3) as native Gaussian splat point clouds and
export splats back to SOG or to the standard 3DGS PLY format.
"""

_VERSION = None


def bl_info_version() -> str:
    """Extension version read from blender_manifest.toml (single source of truth)."""
    global _VERSION
    if _VERSION is None:
        import os
        import tomllib
        try:
            with open(os.path.join(os.path.dirname(__file__), "blender_manifest.toml"), "rb") as f:
                _VERSION = tomllib.load(f).get("version", "0")
        except OSError:
            _VERSION = "0"
    return _VERSION


def register():
    from . import operators
    operators.register()


def unregister():
    from . import operators
    operators.unregister()

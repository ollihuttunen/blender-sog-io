# SPDX-License-Identifier: GPL-3.0-or-later
"""SOG Gaussian Splat I/O for Blender 5.3+.

Import PlayCanvas SOG files (v2, v3) as native Gaussian splat point clouds and
export splats back to SOG or to the standard 3DGS PLY format.
"""

# Keep in sync with "version" in blender_manifest.toml (checked by tests/test_codec.py).
VERSION = "0.1.1"


def bl_info_version() -> str:
    return VERSION


def register():
    from . import operators
    operators.register()


def unregister():
    from . import operators
    operators.unregister()

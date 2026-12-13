# SPDX-License-Identifier: GPL-3.0-or-later
"""Bridges between Blender data (images, point clouds) and :class:`SplatData`."""
from __future__ import annotations

import math
import os
import tempfile
import uuid

import bpy
import numpy as np

from .splat_data import COEFFS_FOR_BANDS, SplatData
from . import transform

UPRIGHT_PROP = "sog_upright"     # object: True when the importer added the Z-up rotation
MODEL_PROP = "sog_model"         # point cloud data: SOG "model" value ("antialiased", "2dgs")

# 3DGS files are Y-down / Z-forward; this object rotation shows them upright in Blender.
UPRIGHT_EULER = (-math.pi / 2.0, 0.0, 0.0)
UPRIGHT_MATRIX = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], np.float64)


# --------------------------------------------------------------------------- WebP via Blender

def _load_image_pixels(path: str) -> np.ndarray:
    img = bpy.data.images.load(path, check_existing=False)
    try:
        img.colorspace_settings.name = "Non-Color"
        img.alpha_mode = "STRAIGHT"
        w, h = img.size
        buf = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(buf)
    finally:
        bpy.data.images.remove(img)
    # Blender stores the bottom row first
    return np.rint(buf * 255.0).astype(np.uint8).reshape(h, w, 4)[::-1]


def read_webp(blob: bytes, name: str = "image.webp") -> np.ndarray:
    """Decode WebP bytes into a uint8 (H, W, 4) array with a top-left origin."""
    fd, path = tempfile.mkstemp(suffix="_" + os.path.basename(name))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(blob)
        return _load_image_pixels(path)
    finally:
        os.remove(path)


def encode_webp(rgba: np.ndarray) -> bytes:
    """Encode a uint8 (H, W, 4) array (top-left origin) as lossless WebP bytes."""
    h, w = rgba.shape[:2]
    img = bpy.data.images.new("sog_tmp_" + uuid.uuid4().hex[:8], w, h, alpha=True, float_buffer=False)
    fd, path = tempfile.mkstemp(suffix=".webp")
    os.close(fd)
    try:
        img.colorspace_settings.name = "Non-Color"
        img.alpha_mode = "STRAIGHT"
        img.pixels.foreach_set((rgba[::-1].astype(np.float32) * (1.0 / 255.0)).ravel())
        img.file_format = "WEBP"
        img.save(filepath=path, quality=100)   # quality 100 = lossless WebP
        with open(path, "rb") as f:
            return f.read()
    finally:
        bpy.data.images.remove(img)
        if os.path.exists(path):
            os.remove(path)


# --------------------------------------------------------------------------- attributes

_KEYS = {"FLOAT_VECTOR": ("vector", 3), "FLOAT4": ("vector", 4), "QUATERNION": ("value", 4),
         "FLOAT": ("value", 1), "FLOAT_COLOR": ("color", 4), "FLOAT2": ("vector", 2)}


def _get_attr(pc, name: str):
    attr = pc.attributes.get(name)
    if attr is None or attr.domain != "POINT" or attr.data_type not in _KEYS:
        return None
    key, comps = _KEYS[attr.data_type]
    n = len(pc.points)
    buf = np.empty(n * comps, np.float32)
    attr.data.foreach_get(key, buf)
    return buf.reshape(n, comps) if comps > 1 else buf


def _set_attr(pc, name: str, data_type: str, arr: np.ndarray):
    attr = pc.attributes.get(name)
    if attr is not None and (attr.data_type != data_type or attr.domain != "POINT"):
        pc.attributes.remove(attr)
        attr = None
    if attr is None:
        attr = pc.attributes.new(name, data_type, "POINT")
    key, _ = _KEYS[data_type]
    attr.data.foreach_set(key, np.ascontiguousarray(arr, np.float32).ravel())


def is_splat_object(obj) -> bool:
    return (obj is not None and obj.type == "POINTCLOUD"
            and obj.data.attributes.get("radiance:base") is not None)


def splat_from_pointcloud(pc, model: str | None = None) -> SplatData:
    n = len(pc.points)
    position = _get_attr(pc, "position")
    base = _get_attr(pc, "radiance:base")
    if position is None or base is None or base.ndim != 2 or base.shape[1] < 4:
        raise ValueError(f"'{pc.name}' is not a Gaussian splat (missing 'radiance:base')")
    scale = _get_attr(pc, "scale")
    if scale is None:
        scale = np.full((n, 3), 0.01, np.float32)
    rotation = _get_attr(pc, "rotation")
    if rotation is None:
        rotation = np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1))

    coeffs = []
    while True:
        a = _get_attr(pc, f"radiance:sh_{len(coeffs)}")
        if a is None or a.ndim != 2 or a.shape[1] != 3:
            break
        coeffs.append(a)
    valid = max(k for k in COEFFS_FOR_BANDS if k <= len(coeffs))
    sh = np.stack(coeffs[:valid], axis=1) if valid else None

    return SplatData(position[:, :3].copy(), scale[:, :3].copy(), rotation[:, :4].copy(),
                     base[:, :3].copy(), base[:, 3].copy(), sh, model).validate()


def create_splat_object(context, name: str, data: SplatData, upright: bool = True,
                        collection=None):
    pc = bpy.data.pointclouds.new(name)
    pc.resize(data.count)
    _set_attr(pc, "position", "FLOAT_VECTOR", data.position)
    _set_attr(pc, "radiance:base", "FLOAT4", np.column_stack([data.dc, data.opacity]))
    _set_attr(pc, "scale", "FLOAT_VECTOR", data.scale)
    _set_attr(pc, "rotation", "QUATERNION", data.rotation)
    if data.sh is not None:
        for k in range(data.sh.shape[1]):
            _set_attr(pc, f"radiance:sh_{k}", "FLOAT_VECTOR", data.sh[:, k, :])
    pc.type = "GAUSSIAN_SPLAT"
    if data.model:
        pc[MODEL_PROP] = data.model

    obj = bpy.data.objects.new(name, pc)
    if upright:
        obj.rotation_euler = UPRIGHT_EULER
        obj[UPRIGHT_PROP] = True
    (collection or context.collection).objects.link(obj)
    return obj


# --------------------------------------------------------------------------- export gathering

def gather_objects(context, use_selection: bool, collection_name: str = ""):
    if collection_name:
        coll = bpy.data.collections.get(collection_name)
        objs = list(coll.all_objects) if coll else []
    elif use_selection:
        objs = list(context.selected_objects)
        if not objs and context.active_object is not None:
            objs = [context.active_object]
    else:
        objs = [o for o in context.view_layer.objects if o.visible_get()]
    return [o for o in objs if o.type == "POINTCLOUD"]


def export_matrix(obj, apply_transform: bool, coordinate_system: str, all_upright: bool):
    if not apply_transform:
        return np.eye(4)
    M = np.array(obj.matrix_world, np.float64)
    to_file = (coordinate_system == "BLENDER_Z_UP") or (coordinate_system == "AUTO" and all_upright)
    if to_file:
        M = np.linalg.inv(UPRIGHT_MATRIX) @ M
    return M


def collect_splats(context, objects, *, apply_transform: bool = True,
                   coordinate_system: str = "AUTO") -> SplatData:
    if not objects:
        raise ValueError("No Gaussian splat objects to export")
    depsgraph = context.evaluated_depsgraph_get()
    all_upright = all(bool(o.get(UPRIGHT_PROP, False)) for o in objects)
    parts = []
    for obj in objects:
        ev = obj.evaluated_get(depsgraph)
        if ev.type != "POINTCLOUD" or ev.data is None:
            continue
        pc = ev.data
        if pc.attributes.get("radiance:base") is None:
            continue
        model = obj.data.get(MODEL_PROP) if obj.data else None
        data = splat_from_pointcloud(pc, model)
        if data.count == 0:
            continue
        M = export_matrix(obj, apply_transform, coordinate_system, all_upright)
        parts.append(transform.apply_matrix(data, M))
    if not parts:
        raise ValueError("None of the objects is a Gaussian splat point cloud with points")
    return SplatData.concatenate(parts)

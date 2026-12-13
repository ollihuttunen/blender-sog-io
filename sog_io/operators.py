# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender operators, menu entries and drag & drop handlers."""
from __future__ import annotations

import os
import time

import bpy
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, StringProperty
from bpy_extras.io_utils import ExportHelper, ImportHelper, poll_file_object_drop

from . import blender_io, ply_codec, sog_codec

GENERATOR = "blender-sog-io"


def _version_string():
    from . import bl_info_version
    return bl_info_version()


class _Progress:
    def __init__(self, context):
        self.wm = context.window_manager
        self.wm.progress_begin(0, 1000)

    def __call__(self, fraction):
        self.wm.progress_update(int(max(0.0, min(1.0, fraction)) * 1000))

    def end(self):
        self.wm.progress_end()


def _ensure_object_mode(context):
    if context.mode != "OBJECT" and bpy.ops.object.mode_set.poll():
        bpy.ops.object.mode_set(mode="OBJECT")


# --------------------------------------------------------------------------- import

class IMPORT_SCENE_OT_sog(bpy.types.Operator, ImportHelper):
    """Import PlayCanvas SOG Gaussian splats (.sog or meta.json)"""
    bl_idname = "import_scene.sog"
    bl_label = "Import SOG"
    bl_options = {"REGISTER", "UNDO", "PRESET"}

    filename_ext = ".sog"
    filter_glob: StringProperty(default="*.sog;*.json", options={"HIDDEN"})
    files: CollectionProperty(type=bpy.types.OperatorFileListElement, options={"HIDDEN", "SKIP_SAVE"})
    directory: StringProperty(subtype="DIR_PATH", options={"HIDDEN", "SKIP_SAVE"})

    upright: BoolProperty(
        name="Z-Up Orientation",
        description="Rotate the object so the splat stands upright in Blender (Z up). "
                    "The point data itself stays in the file's coordinate system",
        default=True)
    clamp_opacity: BoolProperty(
        name="Clamp Opacity",
        description="Clamp SOG v3 opacity values above 1.0 to 1.0",
        default=True)
    select_imported: BoolProperty(name="Select Imported", default=True)

    def invoke(self, context, event):
        return self.invoke_popup(context)

    def _paths(self):
        if self.files and self.directory:
            return [os.path.join(self.directory, f.name) for f in self.files if f.name]
        return [self.filepath]

    def execute(self, context):
        _ensure_object_mode(context)
        imported = []
        for path in self._paths():
            t0 = time.perf_counter()
            try:
                data = sog_codec.read_sog(path, blender_io.read_webp,
                                          clamp_opacity=self.clamp_opacity, max_bands=3)
            except (sog_codec.SogError, OSError, KeyError, ValueError) as e:
                self.report({"ERROR"}, f"{os.path.basename(path)}: {e}")
                continue
            name = os.path.splitext(os.path.basename(path))[0]
            if name.lower() == "meta":
                name = os.path.basename(os.path.dirname(path)) or "SOG"
            obj = blender_io.create_splat_object(context, name, data, upright=self.upright)
            imported.append(obj)
            for w in data.warnings:
                self.report({"WARNING"}, f"{name}: {w}")
            self.report({"INFO"}, f"Imported {name}: {data.count:,} splats, "
                                  f"SH bands {data.sh_bands} ({time.perf_counter() - t0:.1f} s)")
        if not imported:
            return {"CANCELLED"}
        if self.select_imported:
            for o in context.selected_objects:
                o.select_set(False)
            for o in imported:
                o.select_set(True)
            context.view_layer.objects.active = imported[-1]
        return {"FINISHED"}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop(self, "upright")
        layout.prop(self, "clamp_opacity")
        layout.prop(self, "select_imported")


# --------------------------------------------------------------------------- export (shared)

_COORD_ITEMS = [
    ("AUTO", "Auto", "Undo the Z-up rotation added by the SOG importer when every exported object "
                     "has it; otherwise write Blender world coordinates"),
    ("BLENDER_Z_UP", "From Blender Z-Up", "Treat the Blender scene as Z-up and convert it to the "
                                          "Y-down frame used by 3DGS / SOG files"),
    ("NONE", "None", "Write Blender world coordinates unchanged"),
]

_BAND_ITEMS = [
    ("AUTO", "Keep", "Keep the spherical harmonics bands present in the data"),
    ("0", "0 (DC only)", "Colour without view dependence (smallest file)"),
    ("1", "1", "First SH band"),
    ("2", "2", "Up to second SH band"),
    ("3", "3", "Up to third SH band"),
]


class _ExportSplatBase(ExportHelper):
    use_selection: BoolProperty(name="Selected Only", default=True,
                                description="Export only selected Gaussian splat objects")
    apply_transform: BoolProperty(name="Apply Transform", default=True,
                                  description="Bake object location, rotation and scale into the splats")
    coordinate_system: EnumProperty(name="Coordinates", items=_COORD_ITEMS, default="AUTO")
    sh_bands: EnumProperty(name="SH Bands", items=_BAND_ITEMS, default="AUTO")
    collection: StringProperty(name="Collection", default="", options={"HIDDEN"},
                               description="Export this collection (used by Collection Exporters)")

    def _collect(self, context):
        _ensure_object_mode(context)
        objs = blender_io.gather_objects(context, self.use_selection, self.collection)
        data = blender_io.collect_splats(context, objs, apply_transform=self.apply_transform,
                                         coordinate_system=self.coordinate_system)
        if self.sh_bands != "AUTO":
            data = data.with_sh_bands(min(int(self.sh_bands), data.sh_bands))
        return data, objs

    def _draw_common(self, layout):
        layout.use_property_split = True
        if not self.collection:
            layout.prop(self, "use_selection")
        layout.prop(self, "apply_transform")
        row = layout.row()
        row.enabled = self.apply_transform
        row.prop(self, "coordinate_system")
        layout.prop(self, "sh_bands")


class EXPORT_SCENE_OT_sog(bpy.types.Operator, _ExportSplatBase):
    """Export Gaussian splats as PlayCanvas SOG (.sog)"""
    bl_idname = "export_scene.sog"
    bl_label = "Export SOG"
    bl_options = {"REGISTER", "PRESET"}

    filename_ext = ".sog"
    filter_glob: StringProperty(default="*.sog;*.json", options={"HIDDEN"})

    sog_version: EnumProperty(
        name="SOG Version",
        items=[("3", "Version 3", "Current format (PlayCanvas engine 2.x / SuperSplat)"),
               ("2", "Version 2", "Older viewers; SH palette limited to 65536 entries")],
        default="3")
    palette_size: EnumProperty(
        name="SH Palette",
        description="Number of distinct spherical-harmonics entries; larger is more accurate but slower",
        items=[("4096", "4096 (smallest)", "Smallest file, lowest view-dependent colour accuracy"),
               ("16384", "16384 (balanced)", "Similar palette size to SplatTransform defaults"),
               ("65536", "65536 (high quality)", "Most accurate view-dependent colour, ~1-2 MB larger")],
        default="65536")
    bundled: BoolProperty(
        name="Bundled .sog",
        description="Write a single .sog file. Disable to write meta.json and WebP files to the folder",
        default=True)

    def check(self, context):
        changed = False
        want = ".sog" if self.bundled else ".json"
        if self.filename_ext != want:
            self.filename_ext = want
            changed = True
        return super().check(context) or changed

    def execute(self, context):
        t0 = time.perf_counter()
        try:
            data, objs = self._collect(context)
        except ValueError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        path = self.filepath
        if not self.bundled:
            path = os.path.join(os.path.dirname(path), "meta.json")
        progress = _Progress(context)
        try:
            meta = sog_codec.write_sog(
                path, data, blender_io.encode_webp, version=int(self.sog_version),
                palette_size=int(self.palette_size),
                generator=f"{GENERATOR} v{_version_string()}", progress=progress)
        except (sog_codec.SogError, OSError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        finally:
            progress.end()
        for w in data.warnings:
            self.report({"WARNING"}, w)
        bands = meta.get("shN", {}).get("bands", 0)
        self.report({"INFO"}, f"Exported {data.count:,} splats from {len(objs)} object(s) as SOG "
                              f"v{self.sog_version} (SH bands {bands}) in {time.perf_counter() - t0:.1f} s")
        return {"FINISHED"}

    def draw(self, context):
        layout = self.layout
        self._draw_common(layout)
        layout.separator()
        layout.prop(self, "sog_version")
        layout.prop(self, "palette_size")
        layout.prop(self, "bundled")


class EXPORT_SCENE_OT_splat_ply(bpy.types.Operator, _ExportSplatBase):
    """Export Gaussian splats as a standard 3DGS PLY file"""
    bl_idname = "export_scene.gaussian_splat_ply"
    bl_label = "Export Gaussian Splat PLY"
    bl_options = {"REGISTER", "PRESET"}

    filename_ext = ".ply"
    filter_glob: StringProperty(default="*.ply", options={"HIDDEN"})

    include_normals: BoolProperty(
        name="Include Normals",
        description="Write zero nx/ny/nz properties like the original 3DGS training code "
                    "(only needed by a few older tools)",
        default=False)

    def execute(self, context):
        t0 = time.perf_counter()
        try:
            data, objs = self._collect(context)
            ply_codec.write_ply(self.filepath, data, include_normals=self.include_normals)
        except (ValueError, OSError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Exported {data.count:,} splats from {len(objs)} object(s) as PLY "
                              f"in {time.perf_counter() - t0:.1f} s")
        return {"FINISHED"}

    def draw(self, context):
        layout = self.layout
        self._draw_common(layout)
        layout.prop(self, "include_normals")


# --------------------------------------------------------------------------- drag & drop / collection exporters

class SOG_FH_sog(bpy.types.FileHandler):
    bl_idname = "SOG_FH_sog"
    bl_label = "SOG Gaussian Splats"
    bl_import_operator = "import_scene.sog"
    bl_export_operator = "export_scene.sog"
    bl_file_extensions = ".sog"

    @classmethod
    def poll_drop(cls, context):
        return poll_file_object_drop(context)


class SOG_FH_splat_ply(bpy.types.FileHandler):
    """Collection exporter entry for Gaussian splat PLY (import stays with Blender's own PLY)."""
    bl_idname = "SOG_FH_splat_ply"
    bl_label = "Gaussian Splat PLY"
    bl_export_operator = "export_scene.gaussian_splat_ply"
    bl_file_extensions = ".ply"


def menu_import(self, context):
    self.layout.operator(IMPORT_SCENE_OT_sog.bl_idname, text="SOG Gaussian Splats (.sog)")


def menu_export(self, context):
    self.layout.operator(EXPORT_SCENE_OT_sog.bl_idname, text="SOG Gaussian Splats (.sog)")
    self.layout.operator(EXPORT_SCENE_OT_splat_ply.bl_idname, text="Gaussian Splat PLY (.ply)")


classes = (
    IMPORT_SCENE_OT_sog,
    EXPORT_SCENE_OT_sog,
    EXPORT_SCENE_OT_splat_ply,
    SOG_FH_sog,
    SOG_FH_splat_ply,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_import.append(menu_import)
    bpy.types.TOPBAR_MT_file_export.append(menu_export)


def unregister():
    bpy.types.TOPBAR_MT_file_export.remove(menu_export)
    bpy.types.TOPBAR_MT_file_import.remove(menu_import)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)

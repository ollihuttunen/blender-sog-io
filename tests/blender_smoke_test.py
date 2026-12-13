"""End-to-end test inside Blender (background mode):

    blender -b --factory-startup --python tests/blender_smoke_test.py -- [SampleFiles dir]

Imports the sample SOG files with the operators, exports SOG v2/v3 and PLY,
re-imports the results and checks point counts and attributes.
"""
import os
import sys
import tempfile
import time

import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import sog_io  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
SAMPLES = argv[0] if argv else os.path.join(ROOT, "SampleFiles")
failures = 0


def check(name, cond, detail=""):
    global failures
    print(("PASS " if cond else "FAIL ") + name + (f"  {detail}" if detail else ""))
    failures += 0 if cond else 1


def attr(obj, name):
    pc = obj.data
    a = pc.attributes[name]
    key = "value" if a.data_type == "QUATERNION" else "vector"
    comps = 3 if a.data_type == "FLOAT_VECTOR" else 4
    buf = np.empty(len(pc.points) * comps, np.float32)
    a.data.foreach_get(key, buf)
    return buf.reshape(-1, comps)


def select_only(obj):
    for o in bpy.context.selected_objects:
        o.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def main():
    sog_io.register()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    files = [f for f in sorted(os.listdir(SAMPLES)) if f.lower().endswith(".sog")]
    check("sample .sog files found", bool(files), SAMPLES)
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            t = time.perf_counter()
            res = bpy.ops.import_scene.sog(filepath=os.path.join(SAMPLES, f))
            obj = bpy.context.active_object
            n = len(obj.data.points)
            check(f"import {f}", res == {"FINISHED"} and obj.data.type == "GAUSSIAN_SPLAT" and n > 0,
                  f"{n:,} splats, {time.perf_counter() - t:.1f} s")
            ref_pos = attr(obj, "position")

            select_only(obj)
            p = os.path.join(tmp, "out.ply")
            res = bpy.ops.export_scene.gaussian_splat_ply(filepath=p)
            bpy.ops.wm.ply_import(filepath=p)
            ply = bpy.context.active_object
            check("export PLY + native re-import", res == {"FINISHED"} and len(ply.data.points) == n
                  and ply.data.type == "GAUSSIAN_SPLAT"
                  and np.array_equal(attr(ply, "position"), ref_pos))

            for version in ("3", "2"):
                select_only(obj)
                p = os.path.join(tmp, f"out_v{version}.sog")
                t = time.perf_counter()
                res = bpy.ops.export_scene.sog(filepath=p, sog_version=version, palette_size="4096")
                dt = time.perf_counter() - t
                bpy.ops.import_scene.sog(filepath=p)
                back = bpy.context.active_object
                pos = attr(back, "position")
                bbox_err = float(np.abs(np.sort(pos, 0)[[0, -1]] - np.sort(ref_pos, 0)[[0, -1]]).max())
                check(f"export SOG v{version} + re-import", res == {"FINISHED"} and len(back.data.points) == n
                      and bbox_err < 1e-3, f"{dt:.1f} s, {os.path.getsize(p) / 1e6:.1f} MB")
            break  # one file is enough for the export checks
    print("FAILED" if failures else "ALL PASSED", f"({failures} failures)")
    sys.exit(1 if failures else 0)


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    sys.exit(1)

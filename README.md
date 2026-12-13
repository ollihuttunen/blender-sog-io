# SOG Gaussian Splat I/O for Blender

Open **PlayCanvas SOG** Gaussian splat files in Blender 5.3+ by dragging them into the
viewport, edit them with Blender's tools, and save them back as **SOG** or as a standard
**Gaussian splat PLY**.



https://github.com/user-attachments/assets/cf1abcd8-0f78-4bf0-a0ca-0def20c6eaf9



Blender 5.3 added native Gaussian splat support (PLY and SPZ import and rendering), but
it cannot read SOG files, and it cannot export splats at all. This
extension fills both gaps. It is written in pure Python and numpy, with no external
binaries.

| | Import | Export |
|---|:---:|:---:|
| SOG v3 (`.sog` bundle or `meta.json` folder) | ✅ | ✅ |
| SOG v2 | ✅ | ✅ |
| Gaussian splat PLY (3DGS float PLY) | Blender native | ✅ |

Imported splats become **native Blender 5.3 Gaussian splat point clouds**, with the same
attributes Blender's own PLY importer creates (`position`, `scale`, `rotation`,
`radiance:base`, `radiance:sh_0…14`). Everything that works with Blender's own splats
also works here: viewport display, rendering, Geometry Nodes and the Spreadsheet.

## Installation

1. Download `sog_io-x.y.z.zip` from the [Releases](../../releases) page. Do not unzip it.
2. **Drag the zip into the Blender window** and confirm the install, or go to
   **Edit → Preferences → Get Extensions**, open the **⌄** menu in the top right, choose
   **Install from Disk…** and select the zip.

## Usage

### Import

- **Drag and drop** one or more `.sog` files onto the 3D viewport or the Outliner, or
- use **File → Import → SOG Gaussian Splats (.sog)**. This also accepts the `meta.json`
  of an unbundled SOG folder.

Options:

- **Z-Up Orientation** (on by default): 3DGS and SOG data is stored Y-down. The importer
  adds a −90° X rotation to the *object* so the splat stands upright. The point data
  itself is not changed.
- **Clamp Opacity**: SOG v3 can store opacity values above 1.0. Blender expects 0–1,
  so these are clamped.

### Export

- **File → Export → SOG Gaussian Splats (.sog)**
- **File → Export → Gaussian Splat PLY (.ply)**

Both exporters are also available as **Collection Exporters** (Collection properties →
Exporters).

Common options:

| Option | Meaning |
|---|---|
| Selected Only | Export only the selected splat objects. Several objects are merged into one file. |
| Apply Transform | Bake object location, rotation and scale into the splats. Positions, splat shapes and spherical harmonics are all rotated correctly. Non-uniform scale is supported. |
| Coordinates | **Auto** undoes the importer's Z-up rotation, so round trips are lossless. **From Blender Z-Up** converts a Z-up scene to the 3DGS frame. **None** writes Blender world coordinates unchanged. |
| SH Bands | Keep the spherical-harmonics bands, or reduce them to 0–3 for smaller files. |

SOG-only options:

| Option | Meaning |
|---|---|
| SOG Version | **3** (current, default) or **2** for older viewers |
| SH Palette | Number of distinct view-dependent colour entries: 4096, 16384 or 65536 (default) |
| Bundled .sog | Write a single `.sog` file, or a `meta.json` + WebP folder |

Modifiers are applied on export. For example, a Geometry Nodes setup that deletes
points (cropping, cleaning floaters) exports only the remaining splats.

## Quality and performance

Measured with a 1.56 million splat scan (SH degree 3) on a desktop PC:

| | Time | Size |
|---|---|---|
| Import SOG | ~1 s | |
| Export SOG v3 (65536 palette) | ~30 s | 22–23 MB |
| Export PLY | ~1 s | 369 MB |

- Positions, scales and DC colours are reproduced at the precision of the format.
- Rotations: ~0.6° RMS in v3, which is the format's own limit (spec: ≤1.2° max).
- View-dependent colour (SH) RMS error was **0.010** with the 65536-entry palette.
  For comparison, the SOG v3 file written by PlayCanvas SplatTransform for the same scan
  had 0.018.

Blender's bundled numpy has no optimised BLAS. For that reason, the SH palette is built
with tree-structured vector quantisation and local refinement instead of full k-means.

## Limitations / roadmap

- Streamed / LOD SOG (`lod-meta.json`) and the original SOGS v1 layout are not supported
  yet.
- SH band 4 (SOG v3 only) is dropped on import, because Blender renders up to band 3.
- SOG v3 opacity values above 1.0 are clamped on import and never written.
- SOG v3 `blind` data and `extras` are not preserved.
- The `model` field (`antialiased`) is kept on the point cloud as the custom property
  `sog_model` and written back on export. Blender itself does not use it.

## Development

```
sog_io/                Blender extension (this folder is what gets packaged)
  sog_codec.py         SOG v2/v3 reader and writer (numpy only, no bpy)
  ply_codec.py         3DGS PLY reader and writer
  quantize.py          codebooks, Morton ordering, SH palette quantisation
  transform.py         affine transforms incl. SH rotation
  blender_io.py        Blender point clouds and WebP via Blender's image I/O
  operators.py         import/export operators, menus, drag & drop
tests/
  test_codec.py        codec tests in plain Python (numpy + Pillow)
  blender_smoke_test.py end-to-end test in background Blender
```

Run the tests (sample files are not included in the repository; pass a folder that has a
`.ply` and `.sog` versions of the same scan):

```
python tests/test_codec.py path/to/SampleFiles
blender -b --factory-startup --python tests/blender_smoke_test.py -- path/to/SampleFiles
```

Build the installable zip:

```
blender --command extension build --source-dir sog_io --output-dir dist
```

## Credits and licence

- The SOG format and its [specification](https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog/)
  are by PlayCanvas, which open-sourced the format and encourages third-party
  implementations. This extension is an independent implementation and is **not affiliated
  with or endorsed by PlayCanvas**.
- Licensed under the **GNU General Public License v3.0 or later**, as required for
  Blender extensions. See [LICENSE](LICENSE).

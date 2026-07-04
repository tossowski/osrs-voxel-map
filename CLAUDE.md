# CLAUDE.md — Voxel Model → Minecraft-style map

Memory + design notes for this project. Read this first when resuming work.

## What this project does

Takes a **textured 3D model**, voxelizes it at a user-chosen scale, picks a block
colour per voxel from the model's texture, and produces:

1. **An interactive isometric web map** (the most important output) — a Leaflet
   tile pyramid you can pan/zoom, styled like the Overviewer / Minecraft iso look.
2. *(optional)* **A Cubic Chunks Minecraft world** so the model can be loaded
   in-game.

This replaces an older ad-hoc pipeline (see "History" below) that needed Blender
for voxelization and a built C-extension Overviewer for the map.

## How to run

```bash
# interactive map from a model, longest side = 120 voxels
python voxelize_model.py model.glb --size 120 -o output

# also write a Minecraft world + save a flat PNG
python voxelize_model.py model.obj --size 120 -o output \
    --world ./myworld --png render.png

# from a legacy x,y,z,r,g,b voxel text file (skips voxelization)
python voxelize_model.py worldedit/charmander_144x175x230.txt -o output

# huge map at high resolution (auto-uses the chunked, bounded-memory pipeline
# past --size 1500). --texture supplies a base colour the loader can't resolve
# (renamed/relocated maps); a flat map laid in x-y is z-up.
python voxelize_model.py runescape-gielinor-osrs/source/Rs-Map/Rs-Map/Source/Osrs-Map.fbx \
    --up-axis z --texture runescape-gielinor-osrs/textures/image-1.png \
    --size 8000 -o output

# view the interactive map (needs http, not file://)
cd output && python -m http.server      # then open http://localhost:8000/
```

`python -m voxelmc ...` works too. `--help` lists everything.

Dependencies: `numpy`, `Pillow`, `trimesh` (and `tqdm`, optional). See
`requirements.txt`. No Blender, no C build, no Minecraft client required.

## Architecture (`voxelmc/` package)

| Module            | Responsibility |
|-------------------|----------------|
| `voxelmodel.py`   | `VoxelModel` — the shared currency: `coords (N,3 int)` + `colors (N,3 uint8)`, MC axes (x east, **y up**, z south), shifted to origin. Loads/saves legacy `x,y,z,r,g,b` text. `.rotated(k)` yaws the model `k·90°` about the up axis (used for the 4 cardinal views). |
| `voxelizer.py`    | trimesh: load → flatten to textured **parts** → `mesh.voxelized(pitch)` → `.fill()` → per-voxel colour from the nearest part's own texture (per-texel, so small features survive), else vertex colour, else grey fallback + warning. Colour sampling runs `closest_point` in **batches** (memory bounded — see design notes). Loads native trimesh formats, `.dae` via `pycollada`, and `.fbx`/`.3ds`/etc via the **assimp CLI** (converts to glb; pyassimp is a fallback). Per-part albedo is re-resolved from sibling `<material>_Alb*.png` files because assimp often mis-assigns the base-colour map; `--texture PATH` overrides it for parts whose image the loader can't resolve (renamed/relocated maps). `--up-axis` accepts a sign (`-z`) to flip upside-down models. `voxelize_chunked()` is the bounded-memory path (see design notes): same load/colour, but voxelizes one x-z **chunk** at a time from a submesh and writes a `ChunkStore`. Unsupported/missing-dep formats raise an actionable error. |
| `voxelstore.py`   | `ChunkStore` — on-disk staging for the chunked pipeline: one `.npz` per occupied x-z chunk (`{cx}_{cz}.npz`, global int32 coords + uint8 colours) + `meta.json` (pitch, chunk edge, global voxel bounds). Small LRU read cache so adjacent render bands reuse loaded chunks. Trades disk for bounded RAM. |
| `isometric.py`    | **Core feature.** Renders the voxel grid in 2:1 dimetric (top + two sides, shaded). No game/C-build needed. Face drawing/shading is shared via `_draw_faces`. `render()` builds the whole image (used for `--png`); `render_native_tiles()` renders straight to 256px map tiles **one horizontal band at a time** so a huge model never needs the full canvas in memory; `render_native_tiles_streaming(store, rot_k)` does the same straight from a `ChunkStore`, loading only the chunks each band touches (rotated on the fly) and building a *local* occupancy — so neither the voxels nor the occupancy set is ever held whole. `canvas_size()` / `_store_screen_geometry()` report image size without rendering. Two optional quality knobs threaded through **every** path (`--ao`, `--antialias`): `ao=True` is smooth lighting (ambient occlusion — per-vertex darkening gouraud-shaded across each face via `_paint_ao`/`_gouraud_face`, using the same occupancy set the flat path uses); `antialias=k` supersamples each tile/canvas `k`× then LANCZOS-downsamples for smooth cube edges. Both off by default → the original `_draw_faces` flat path runs unchanged (byte-identical). |
| `webmap.py`       | Builds the interactive map: one tile pyramid **per cardinal direction** under `tiles/{dir}/{z}/{x}/{y}.png` (all sharing one CRS/native zoom) + a self-contained Leaflet `index.html` with a rotate control. Native zoom comes from `isometric.render_native_tiles`; coarser zooms are downsampled from 2×2 tiles **already on disk** (bounded memory). `build_streaming(store, …)` is the chunked counterpart (native tiles via `render_native_tiles_streaming`, same on-disk downsampler). |
| `world_writer.py` | Clean port of `worldedit/main.py`: writes voxels into Cubic Chunks `.3dr` region files of a fresh world. |
| `nbt.py`          | NBT / MCR reader-writer for the Cubic Chunks format (copied verbatim from `worldedit/nbt.py`). |
| `cli.py`          | Argparse entry point wiring it all together. Picks the **chunked** pipeline automatically past `--size 1500` (`CHUNK_THRESHOLD`); `--chunk N`/`--keep-chunks` tune it; `-j/--jobs N` sets tile-render/downsample worker processes (default = all cores). `--png`/`--world` only run on the in-memory path. |
| `data/`           | `defaultworld.zip` (empty world), `default.3dr` (region template), `default_chunk.gz` (empty-chunk NBT template). Copied from `worldedit/`. |

## Key design decisions

- **Render the isometric map directly from voxels, not via the C Overviewer.**
  The original flow wrote a world then ran CubicChunksMapViewer (a C-extension
  build of Overviewer for cubic chunks). That's heavy and brittle. We render in
  pure Python/PIL — same look, fully self-contained — then make it *interactive*
  the same way Overviewer does: a **Leaflet tile pyramid**, not a flat image.
  (User explicitly asked for interactive, referencing the Overviewer.)

- **Isometric projection.** `screen_x = (x−z)·s`, `screen_y = (x+z)·s/2 − y·s`.
  View direction is the (1,1,1) corner, so paint back-to-front by ascending
  `x+y+z` (painter's algorithm). Visible faces are +y (top), +x (right), +z
  (left); a face is skipped if its neighbour cell is filled, and a cube is
  skipped entirely if all of +x,+y,+z neighbours are filled (fully occluded).
  Shading: top 1.0, right 0.80, left 0.62 (flat per face — the default).

- **Smooth lighting (AO) + anti-aliasing as opt-in quality knobs (`--ao`,
  `--antialias k`).** The default flat 3-tone shading reads as one big flat area
  across a field of same-coloured voxels (no depth cues), and native tiles are
  drawn at 1× so diagonal cube edges are jagged when you zoom in. Both are now
  optional, threaded through *every* render path (`render`, `render_native_tiles`,
  and the streaming/parallel band renderer + workers). **AO** is Minecraft-style
  smooth lighting: each face vertex is darkened by how many of the three voxels
  touching it (two edge neighbours + the diagonal) are present (`AO_CURVE`,
  level 0..3), and the four corner values are **gouraud-interpolated** across the
  face. PIL's `polygon` only flat-fills, so the AO path rasterises into a NumPy
  RGBA buffer (`_paint_ao` → `_gouraud_face`): a cube face is a parallelogram, so
  the corner→pixel map is affine/invertible — we solve each pixel's `(u,v)` face
  coordinate and bilerp brightness (corners nudged ~0.5px out so adjacent faces
  meet seamlessly; opaque back-to-front compositing covers overlaps). Neighbour
  presence uses the **same occupancy set** each path already has (packed int keys
  via `_pack_occupancy`; streaming reuses its local per-band set + plan strides,
  so AO at chunk seams is as approximate as the existing face culling — fine, the
  compositing paints over it). **Anti-aliasing** is orthogonal SSAA: draw the
  tile/canvas at `k`× (scale every projected coord + `s`/`half` by `k`) then
  LANCZOS-downsample — smooth silhouettes, unchanged tile geometry/native zoom,
  peak RAM ×`k²` (still bounded per band). Pairs well with AO (its gouraud faces
  keep interiors smooth; SSAA cleans the edges). **When both are off the original
  flat `ImageDraw` path runs untouched — verified byte-identical (`aa=1` scales by
  1, the LANCZOS downsample is a no-op); streaming serial==parallel stays
  byte-identical with AO+AA on too.** AO adds a Python-per-face rasterise, so it's
  slower — a quality pass, not the default.

- **Memory-bounded colour sampling (the other OOM at large `--size`).** Even
  before rendering, a big fill (e.g. timmy+tommy FBX at `--size 200` ≈ 1.1 M
  voxels) got killed inside `trimesh.proximity.closest_point`: it gathers, for
  every query point, all candidate triangles its bounding sphere might touch and
  `np.concatenate`s them into one array — here ~92 M entries. We feed the voxel
  centres through `closest_point` in **batches** of 20 k (`_sample_part_colors`),
  so that intermediate scales with the batch, not the voxel count. timmy+tommy at
  `--size 200` now finishes 4 directions at ~1.7 GB peak (was OOM-killed past
  6 GB). The remaining peak is trimesh's own `voxelized()` step.

- **Memory-bounded rendering (so big models aren't OOM killed).** A full
  `width×height` RGBA canvas grows quadratically and is what got the process
  killed. `render_native_tiles` instead renders the native zoom **band by band**:
  each band is one `width×256` strip, voxels are depth-sorted once and a band
  draws only the voxels whose footprint (anchor ±`s` px) touches it, then the
  band is sliced into that row of 256px tiles and freed. Coarser zoom levels are
  built by reading 2×2 child tiles **back off disk** and downsampling — never
  more than a handful of tiles in memory. Verified byte-for-byte identical to the
  in-memory `render()`. (`render()` is kept only for `--png`.)

- **Chunked pipeline for arbitrarily large maps (bounded RAM, not just bounded
  canvas).** The in-memory path holds the *whole* model three times over — the
  voxel array, the global `occupancy()` set, *and* trimesh's whole-mesh
  `voxelized()` — each of which OOMs at large `--size` (the OSRS world-map FBX
  capped ~`--size 1500`). The chunked path partitions the **x-z ground plane**
  into `--chunk`-voxel columns (full height) and streams: (1) `voxelize_chunked`
  voxelizes one chunk at a time from a **submesh** (so the dense grid spans one
  chunk, not the map) and colours it against that submesh — colouring against the
  global 2 M-face mesh per chunk was an O(chunks) tree-query trap (minutes→hours);
  it writes a `ChunkStore` on disk. (2) `render_native_tiles_streaming` renders
  band by band, loading only the chunks each band touches (rotated for the active
  yaw on the fly) and building a **local** occupancy from just those chunks. Peak
  RAM is set by chunk/band size, not total voxels: the OSRS map runs `--size 2000`
  (2.57 M voxels, OOM before) at **~1.7 GB**, `--size 4000`+ flat. Output is the
  **surface shell** (a per-chunk `.fill()` isn't watertight) — identical from
  outside, since the renderer only draws exposed faces. Cross-chunk seam culling
  is approximate but back-to-front compositing paints over it; verified
  **byte-identical** to the in-memory tiles on a shared voxel set.

- **Parallel tile rendering + downsampling (`-j/--jobs`, default = all cores).**
  Memory was already bounded; this is pure throughput for the phase the big-map
  user actually waits on ("Rendering" bands + "Tiling" downsample). Both are
  embarrassingly parallel and now run across a `ProcessPoolExecutor`: in
  `isometric.render_native_tiles_streaming`, each **band** is dispatched to a worker
  that re-opens the `ChunkStore` and renders its own bands (peak RAM = band size ×
  jobs, still bounded; contiguous `chunksize` keeps each worker's LRU chunk cache
  warm for its diagonal strip); in `webmap._build_lower_zooms`, the zoom levels stay
  sequential (each averages the one above) but every **tile within a level** is built
  in parallel — and the coarsest-but-one level (a quarter of the native image) is
  where a huge map spends most of its tiling time. Output is **byte-identical** to
  the serial path (bands/tiles are independent and each output tile is written by
  exactly one task; verified on a multi-chunk store). Worker plumbing:
  `_streaming_plan` factors out the per-yaw constants so a band — or a worker
  rebuilding the plan from the store root — only does its own slice;
  `_render_streaming_band` is the extracted per-band body shared by serial and
  parallel. Both phases route through `isometric._parallel_map`, which **degrades
  gracefully on `BrokenProcessPool`** exactly like the voxelize path: at large
  `--size` a single band strip is big (`width×256×4` bytes — ~100 MB on the OSRS
  map at `--size 8192`), so N workers rendering N bands at once can trip the OOM
  killer; `_parallel_map` keeps the bands/tiles already written to disk, retries
  only the unfinished items with **half** the workers, and recurses down to
  in-process serial — always completing. It also caps each render worker's
  BLAS/OpenMP to one thread (in `_band_worker_init`) against oversubscription. Per-
  worker render RAM scales with `--block-size` (band width), so a **smaller
  `--block-size`** (or lower `-j`) keeps the render phase parallel within RAM. The
  serial path (`--jobs 1`) is unchanged. (Verified byte-identical after a forced
  mid-run worker kill.)

- **Parallel chunked voxelize/colour (`voxelize_chunked`, same `-j/--jobs`).** The
  per-chunk loop (submesh build → `voxelized()` → `closest_point` colour) is the
  other embarrassingly-parallel hotspot. The shared mesh arrays (verts/faces/UV/
  vcols/face_part — hundreds of MB on a 2 M-face model) must **not** be pickled per
  task, so the parallel path (`_voxelize_chunks_parallel`) publishes them to a
  module global `_VOX_CTX` **before** a `fork`-context `ProcessPoolExecutor` spawns,
  and workers inherit them copy-on-write; each task ships only `(cx, cz, face_ids)`.
  Workers run the extracted `_voxelize_one_chunk` and **write their own `.npz`
  straight to the store** (matching `ChunkStore.write_chunk`'s format byte-for-byte
  — this also parallelises the many-small-file output that dominates on a slow
  `/mnt/c` mount); the parent just folds the returned keys/counts back into the
  store. Requires the `fork` start method (Linux/WSL — falls back to serial with a
  note elsewhere); verified **byte-identical** to serial on the shark FBX (13
  chunks, ~3.5× on 6 workers). Memory stays bounded: COW-shared mesh + **jobs ×**
  one chunk's transient — and that multiplier is the catch: at large `--size` a big
  chunk's `voxelized()` grid is sizable, so N workers running N big chunks at once
  can trip the OS OOM killer (it did on the OSRS map at `--size 8192`, `-j 12`),
  surfacing as `BrokenProcessPool`. So `_voxelize_chunks_parallel` **degrades
  gracefully**: chunks that finished are already on disk (workers write their own
  `.npz`), so on a broken pool it keeps those and retries only the *unfinished*
  chunks with **half** the workers, recursing down to in-process serial — always
  completing at the most parallelism the machine sustains, byte-identical (verified
  by force-killing a worker mid-run). A pool `initializer` also caps each worker's
  BLAS/OpenMP to one thread (`_limit_worker_threads`) to avoid CPU/memory
  oversubscription. Per-chunk memory scales with `--chunk`²×height, so a **smaller
  `--chunk`** (or lower `-j`) is the knob to stay parallel within RAM. The serial
  path (`--jobs 1`) is unchanged.

- **Four cardinal directions (Overviewer-style rotation).** `--directions {1,2,4}`
  (default 4). Each view is `VoxelModel.rotated(k)` (yaw `k·90°` about y) tiled
  into `tiles/r{k}/…`. All directions share **one** CRS/native zoom (taken from
  the *largest* view, since a 90° yaw swaps the x/z extents), so a voxel stays the
  same on-screen size whichever way you face; a smaller view just fills fewer
  tiles inside the shared bounds (missing tiles → a bundled 1×1 transparent
  `errorTileUrl`). The Leaflet page has a rotate control + ←/→ keys that swap the
  active tile layer's `{dir}`. Labels SE/SW/NW/NE name the camera corner
  (x east, z south); the control is hidden when there's only one direction.

- **Leaflet CRS.** Custom `L.CRS.Simple` with `transformation=(1,0,1,0)` (y points
  down so the image isn't flipped) and `scale(z)=2^(z−NATIVE)` so 1 image pixel =
  1 map unit at native zoom. `maxNativeZoom=NATIVE`, map `maxZoom=NATIVE+4` to
  allow zooming past native. Leaflet 1.7.1 is bundled from the Overviewer assets
  for offline use.

- **Trimesh, not Blender, for voxelization.** Removes the `bpy` dependency.
  `--size N` = longest model dimension in voxels (the "scale" knob) → `pitch =
  max(extents)/N`. `--up-axis` remaps the model's up axis to MC's y (default y;
  use z for many CAD/STL exports). It also accepts a leading `-` (`--up-axis=-z`,
  note the `=` so argparse doesn't read it as a flag) to flip models whose "up"
  points toward the negative end — e.g. the Isabelle FBX is Z-long with the head
  at −Z, so it needs `--up-axis=-z` to stand upright.

- **FBX/non-native formats via the assimp CLI.** trimesh can't read FBX, and the
  `pyassimp` binding is brittle (crashes on bones/metadata with current
  libassimp). So we shell out to the `assimp` command-line tool, converting to a
  temp `.glb` *written beside the source* (so relative external textures
  resolve), then load that with trimesh. `pyassimp` remains a geometry-only
  fallback. Requires `apt install assimp-utils` (or `brew install assimp`).

- **Colour sampling is per-part, per-texel.** A multi-material model is flattened
  into parts (`Scene.dump(concatenate=False)`, which bakes node transforms);
  each part keeps its own UVs + texture. We do NOT use `Scene.to_geometry()` /
  texture-atlas merge — that scrambles UVs/colours. One `closest_point` over the
  merged geometry + a face→part map lets each voxel sample its part's own image
  per-texel (small features like eyes survive; per-vertex baking loses them).
  Critically, assimp's FBX→glTF often assigns the *wrong* image as base colour
  (e.g. occlusion/curvature → washed-out), so per part we re-resolve the true
  albedo from a sibling `<material>_Alb*.png` by material name when present.
  Fallbacks: part vertex/face colour, then flat grey (with a warning).

- **Drop voxels with no valid colour (the "random black squares").** Three distinct
  causes all produced black voxels and are now culled in `_sample_part_colors`
  (which returns a per-voxel `valid` mask; both `voxelize` and the chunked
  `_voxelize_one_chunk` drop the flagged voxels): (1) a **degenerate (zero-area)
  nearest triangle** makes `points_to_barycentric` divide by zero → NaN
  barycentrics ("invalid value encountered"), which cast to black `(0,0,0)`; we
  flag `~isfinite(bary)`. (2) **Cutout textures** — OSRS tree leaves / fountain are
  `alphaMode:MASK` materials whose *transparent* texels carry black RGB, so a voxel
  whose nearest surface point lands on one samples `[0,0,0,0]` (finite, so the NaN
  check passes it). `_extract_parts` records each part's `alpha_cutoff` from the
  material (MASK → its `alphaCutoff`, default 0.5; BLEND → drop only
  fully-transparent), and the texture branch flags voxels whose sampled alpha is
  below it. Verified on `lumbridge/scene.gltf`: 834 voxels dropped at `--size 120`,
  **0 pure-black voxels remain** (legitimately-dark *opaque* texels keep their
  colour). The `np.errstate` around `closest_point`/`points_to_barycentric` silences
  the now-handled divide warning. (3) **Pure-black baked vertex colours** — the OSRS
  Environment Exporter assigns HSL lightness 0 (→ RGB ~0) to a subset of *opaque,
  untextured* faces, notably roof faces that should carry the roof colour, so they
  sample as solid-black voxels — the "random black rectangles on Falador rooftops."
  These are finite (pass the NaN check) and opaque (pass the cutout-alpha check) and
  aren't double-textured geometry, so only a vertex-colour brightness test catches
  them: the vcols branch flags samples with `max channel ≤ _BLACK_VCOL_MAX` (=12;
  the artifact clusters at <4, and 12 stays clear of the continuum of legitimately
  dark opaque colours). Verified on `reg_12084` (Falador): ~2,070 black roof voxels
  dropped at region-voxels 200, roofs render clean red with no visible holes (the
  black faces were thin overlays interspersed with correctly-coloured roof voxels).
  Applies to *vertex-colour* parts only — dark **texture** texels are legit detail
  (e.g. hieroglyph/leaf textures) and are kept.

## Cubic Chunks format (from the CubicChunksMapViewer README)

- `.3dr` region files named `regionX.regionY.regionZ.3dr`; each holds a **16×16×16
  grid of chunks** (vanilla is 32×32). Each chunk is **16×16×16** blocks.
- region = blockcoord // 256, chunk = blockcoord // 16.
- A cubic chunk stores **one** section; its y is a separate `Level.y` field
  (vanilla packs up to 16 sections with y inside each). Always GZip compressed;
  no compression-type byte in the chunk header (just a 4-byte length).
- Block arrays in the template are indexed `[y, z, x]`. Block id = `Blocks` (low 8
  bits) + `Add` nibble (high 4 bits); `Data` is the 4-bit metadata.

## Status / caveats / TODO

- ✅ Isometric render, interactive Leaflet map, trimesh voxelizer + texture
  colour, and Cubic Chunks world write are all implemented and tested on the
  bundled torus/charmander voxel files and a generated textured box.
- ✅ **4 cardinal directions** + **memory-bounded (band) tile rendering** are
  implemented and tested: the band path is byte-identical to `render()` and uses
  ~⅔ the peak RSS on the 486³ torus (177 MB vs 294 MB — the gap widens with size);
  all 4 rotations are distinct and tile correctly under one shared CRS.
- ✅ **Batched colour sampling**: timmy+tommy FBX at `--size 200` (1.1 M voxels)
  used to be OOM-killed in `closest_point`; now runs end-to-end (4 directions) at
  ~1.7 GB peak.
- ✅ **Chunked pipeline (`voxelmc/voxelstore.py` + `voxelize_chunked` +
  `render_native_tiles_streaming` + `webmap.build_streaming`)** removes that last
  ceiling (trimesh's whole-mesh `voxelized()`). Auto-engages past `--size 1500`.
  Tested on the **OSRS world-map FBX** (`runescape-gielinor-osrs/`, 2 M faces,
  z-up, `--texture` = `textures/image-1.png` since the FBX's `Runescape-Basemap.png`
  ships renamed): `--size 2000` (2.57 M voxels) builds the full pyramid at **1.7 GB**
  peak where the in-memory path OOM-killed; streamed tiles are **byte-identical**
  to the in-memory renderer on a shared voxel set (rot 0 + 1); the map renders as
  the recognisable RuneScape map with seamless chunk boundaries.
- ⚠️ **Chunked path is map-only**: surface shell (no solid fill), and `--png` /
  `--world` aren't supported on it (they need the whole model in memory). Chunking
  is over x-z with full-height columns — ideal for map-shaped models; a very tall
  *and* wide dense model would want 3D chunks (not yet done).
- ⚠️ **In-game per-voxel colour is NOT wired up.** `world_writer` places one
  solid `--world-block-id` (default 1 = stone) per voxel — the shape loads in
  game but is single-colour. The faithful colour lives in the isometric map.
  Arbitrary in-world colour needs the user's specific colour-block mod; the prior
  art used OpenBlocks "canvas" tile entities — see `worldedit/model.py`
  (`ColorModel`) and `worldedit/util.py` (`get_closest_color_id`, an HSV→Lab
  palette KDTree, which depends on `colorspacious`).
- ⚠️ World write can't be verified in a real client here; the NBT round-trips
  correctly (read back the written chunks → correct block counts/coords).
- ✅ **Parallelised throughout (`-j/--jobs`, default = all cores)**, every stage
  byte-identical to serial: chunked **voxelize/colour** (`voxelize_chunked`, fork +
  COW-shared mesh, workers write their own `.npz`), native **band render**
  (`render_native_tiles_streaming`), and per-zoom **downsample**
  (`_build_lower_zooms`). ~3.5× on 6 workers for chunked voxelize (shark FBX) and
  ~3.3× on 8 for tiling on a modest store; both scale better at large `--size` and
  on slow `/mnt/c` I/O, where overlapping the many-small-file reads/writes is the
  win. `--jobs 1` reproduces the old serial behaviour exactly. **All three stages
  degrade gracefully on a `BrokenProcessPool` (OOM)** — voxelize via
  `_voxelize_chunks_parallel`, render+downsample via `isometric._parallel_map` —
  halving workers down to serial and keeping finished work on disk (verified
  byte-identical after a forced mid-run worker kill on both the voxelize and the
  render pools).
- Possible next steps: 3D chunking for tall+wide dense models; wire up real
  coloured in-world blocks; the per-direction renders are still sequential (each is
  already internally parallel, so this only helps when cores outnumber a single
  direction's bands).

## History (the original ad-hoc pipeline, kept under `worldedit/`)

- `worldedit/voxelize.py` — voxelized **in Blender** (`bpy`), wrote `x,y,z,r,g,b`
  text files (`torus_*.txt`, `charmander_*.txt`).
- `worldedit/main.py` — read those → wrote Cubic Chunks `.3dr` files (its colour
  code was mid-experiment/hardcoded; not fully wired).
- `worldedit/model.py` — schematic + OpenBlocks-canvas colour writer.
- `CubicChunksMapViewer/` — fork of Minecraft-Overviewer patched for cubic chunks;
  the original (heavy) interactive-map renderer. We borrow only its bundled
  `leaflet.js`/`leaflet.css`.

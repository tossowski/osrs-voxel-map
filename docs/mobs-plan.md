# Design: Moving mobs (NPCs) on the rendered OSRS voxel map

Status: **planned, not yet implemented.**

The goal is to add living **mobs** (OSRS NPCs) that stand and wander on top of the
rendered voxel terrain in the interactive Leaflet map (e.g. `full_map/index.html`),
using **real spawn locations**, **rendered model sprites** decoded from the game
cache, and a **per-region toggle** to enable/disable NPCs region by region.

## What the game cache contains (investigated)

- The cache is a standard OSRS flat-file cache (`main_file_cache.dat2` +
  `idx0..24`); `xteas.json` is empty, so map data is unencrypted.
- **NPC *definitions* ARE in the cache** — config index 2, group 9: id → name,
  size, model ids, recolour/retexture, scale, options. Models live in index 7.
- **NPC *spawn positions* are NOT in the cache** — they are server-side in OSRS.
  Index 5 map "locations" (`lX_Y`) are scenery (trees/walls), not NPCs. So real
  placement needs an **external spawn dataset** (identity still comes from cache).
- The dev environment has **no Java and no cache libraries**, so we write a small
  pure-Python cache reader.

## The coordinate mapping already exists and is exact

`voxelmc/regionmap.py` places each region on a shared voxel grid from its region
id. The constants are recoverable at runtime from the store's `meta.json` +
`voxelized_regions.json` manifest. Example (`full_map`): 91 regions,
`region_x∈[16,18]`, `region_y∈[33,64]`, `region_voxels=300`, `pitch=0.21333` →
`vpt = 1/pitch = 4.6875` voxels/tile, `block_size=12`, bounds max `bx1=909,
bz1=9902`, 4 directions `r0..r3`.

Anchor `rx0 = min region_x`, `ry_ref = max region_y`. World tile `(wx, wy)` →
voxel column:

```
global_x = round((wx - rx0*64) * vpt)
global_z = round(((ry_ref+1)*64 - wy) * vpt)
```

Surface height = the top voxel present at that `(x,z)` column in the ChunkStore.
Project a voxel to a native-image pixel per rotation by **reusing**
`isometric._rotate_coords(coords,k,bx1,bz1)` +
`isometric._store_screen_geometry(store,k,block_size,bx1,bz1)` (gives `s, half,
ox, oy`): `px=(x'-z')*s+ox`, `py=(x'+z')*half - y*s + oy`. In Leaflet,
`map.unproject([px,py], NATIVE)` is the marker position — the same math that laid
the tiles, so it lines up.

## Constraints

- The mob layer is a **post-processing step** that runs *after* a map is built,
  reads the ChunkStore **read-only**, and writes new files (sprites, JSON, JS)
  into the output dir. It never modifies the voxelize/render pipeline.
- Develop/verify against a **small separate test map** (e.g. a 1–2 region
  Lumbridge store), never a large in-progress build.

## Approach — four new modules + a CLI

### 1. `voxelmc/rs_cache.py` — minimal OSRS cache reader
- Read `.dat2` + `.idxN`: index entry (length, first sector), walk the 520-byte
  sector chain (8-/10-byte headers for large archives), reassemble container bytes.
- Container decode: compression byte (0 none / 1 bzip2 / 2 gzip), 4-byte lengths,
  strip trailing 2-byte version; bzip2 needs the `BZh1` header prepended, gzip via
  `zlib`.
- Reference table (index 255) → group→file counts/ids; **group unpack** (JS5
  trailing chunk table) to split a group into per-file blobs.
- `NpcDefinition` opcode decoder (RuneLite-equivalent): name, size, model ids,
  recolour src/dst, retexture, `resizeX/Height/Z`, options. `load_npc(id)`.

### 2. `voxelmc/rs_model.py` — decode + render NPC models to iso sprites
- Decode RS model group from index 7 (RuneLite `ModelData.decode`, modern-format
  variant): vertices, faces, face HSL colours, render types/priorities, textures.
- Merge the NPC's model ids; apply recolour (HSL swap) and `resizeX/Height/Z`.
- Project + rasterize per direction `k∈{0,1,2,3}` using the **same iso projection
  as `isometric.py`**; painter's-algorithm face fills (PIL `polygon`) with HSL→RGB
  colours and normal-based shading. Write `sprites/<npcId>_r<k>.png` (transparent)
  + a per-sprite **feet anchor** offset so JS aligns feet to the tile. Dedupe by
  npc id. **Highest-risk module** (model format decode) — verify early on a simple
  NPC (chicken/goblin); keep a colored-billboard fallback if a model fails.

### 3. `voxelmc/npc_spawns.py` — obtain + place spawns
- Spawn source (cache has none): `data/npc_spawns.json` of
  `{npcId, name, x, y, plane}`, primary via `tools/fetch_npc_spawns.py` querying
  the **OSRS Wiki** (`action=cargoquery` location data) cached to JSON; fallback to
  a **user-supplied JSON**. Filter to regions in `voxelized_regions.json`.
- For each spawn: world tile → voxel column → surface `y` from the store (drop
  columns with no surface). Compute a **wander patch** (reachable neighbour surface
  voxels within the NPC's wander radius); project home + patch to per-direction
  native pixels.
- Group by region id; emit `mobs.json`:
  `{meta:{native}, regions:{<id>:[{npcId,name,size,anchor,waypoints:{r0:[[px,py],..],..}}]}}`.

### 4. `voxelmc/mob_overlay.py` — build-time injector + runtime JS/CSS
- Emit `mobs.js` + `mobs.css`; inject a `<script>` tag + a region-toggle control
  into a copy-augmented `index.html` (only after the map build is done).
- Runtime JS: load `mobs.json`; per mob a Leaflet `L.marker` with a `L.divIcon` of
  the current direction's sprite, positioned via `map.unproject([px,py], NATIVE)`.
  A timer picks a random adjacent waypoint and **tweens** (requestAnimationFrame in
  native-pixel space) → wandering. Hook into the existing `showDir(i)` so a rotation
  swaps each marker's sprite to `r<k>` and repositions. **Region toggle panel**:
  checkbox list of present region ids (+ all/none), show/hide markers, persisted in
  `localStorage`. Optional per-region marker cap for performance.

### CLI: `voxelize_osrs_mobs.py`
Thin orchestrator (mirrors `voxelize_osrs.py`): opens the store **read-only**,
recovers anchor/vpt/block-size from meta+manifest, reads the cache, ingests spawns,
renders sprites (parallel via `isometric._parallel_map`), writes `mobs.json` +
`mobs.js` + `mobs.css` + `sprites/`, and augments `index.html`. Args: `--map-dir`,
`--cache-dir`, `--spawns`, `--regions`/`--region-cap`, `-j/--jobs`.

## Files
- **Add**: `voxelmc/rs_cache.py`, `voxelmc/rs_model.py`, `voxelmc/npc_spawns.py`,
  `voxelmc/mob_overlay.py`, `tools/fetch_npc_spawns.py`, `voxelize_osrs_mobs.py`.
- **Reuse (no change)**: `isometric._rotate_coords`, `_store_screen_geometry`,
  `_parallel_map`; `voxelstore.ChunkStore.open/read_chunk`; `regionmap.region_xy`.
- **Augment after build**: output `index.html` (via a copy).

## Phasing (de-risk in order)
1. `rs_cache.py` — read NPC defs; dump `id→name` for a handful, verify vs wiki.
2. `rs_model.py` — render one NPC sprite (goblin/chicken/cow), eyeball angle/colours.
3. Coordinate/placement pipeline on a **1–2 region test store**.
4. `npc_spawns.py` + a small hand-written test `npc_spawns.json`; then wire the wiki fetch.
5. `mob_overlay.py` JS: markers, wander tween, rotation sprite-swap, region toggle.
6. End-to-end on the test store; only apply to a full map once it has finished.

## Risks
- **Model decode** is the main risk (several RS model format variants) — verify
  early; keep a billboard fallback.
- **Spawn dataset** quality depends on the external source; network for the wiki
  fetch may be limited — accept a user-supplied JSON.
- Performance: dedupe sprites per npc id; cap markers per region; tween with rAF.

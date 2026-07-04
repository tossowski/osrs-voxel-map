"""Incremental, stitched OSRS region maps.

The OSRS Environment Exporter writes one region at a time, each **recentered to
its own local frame** (X in ~[0, 64], Z in ~[-64, 0]; 1 glTF unit = 1 game tile,
Y is height).  Regions do *not* carry world coordinates, so to stitch many
regions into one map we must place each at a global offset derived from its
region id, and -- critically -- voxelize every region at the **same fixed pitch**
so voxels land on one shared grid (``--size``/``max_dim`` would give each region
its own pitch and they wouldn't tessellate).

This module voxelizes one region at a time into a persistent
:class:`~voxelmc.voxelstore.ChunkStore` (bounded memory: only one region is ever
held), keyed by **global** voxel indices anchored so the batch's min corner is 0
(the streaming renderer assumes a 0-origin grid).  After each region the web map
can be re-rendered from the store, so a long build can be watched live by opening
``index.html`` -- viewing is read-only and never interrupts the build.

Region id <-> region coordinate::

    region_x = region_id >> 8      # 64-tile columns, east is +region_x
    region_y = region_id & 0xFF    # 64-tile rows,    north is +region_y

A region is 64x64 tiles, so at ``region_voxels`` voxels across a region the shared
pitch is ``64 / region_voxels`` units/voxel (e.g. 500 -> 0.128).

Voxels use the standard Minecraft axes shared with the rest of the package and
assumed by the renderer: **x east, y up, z south** (the same straight-through
mapping the generic voxelizer uses -- no axis is negated).  Because the isometric
renderer and its SE/SW/NW/NE direction labels are defined against that convention,
getting z's sign wrong here mirrors the whole map, so we keep +z = south exactly
like ``voxelizer.py``.
"""

from __future__ import annotations

import os

import numpy as np

from . import voxelizer
from .voxelstore import ChunkStore

REGION_TILES = 64  # an OSRS region is 64x64 game tiles


def region_xy(region_id: int) -> tuple[int, int]:
    """``region_id`` -> ``(region_x, region_y)`` (64-tile grid coordinates)."""
    return (region_id >> 8, region_id & 0xFF)


def region_ymin(gltf_path: str):
    """Cheapest possible read of a region's minimum vertex Y (source units).

    The glTF spec requires every ``POSITION`` accessor to carry ``min``/``max``,
    and the exporter bakes no node transforms (X in [0,64], Z in [-64,0] straight
    through -- verified: no ``translation``/``matrix`` nodes), so the smallest
    ``POSITION.min[1]`` is the region's ground/basement floor without loading any
    mesh.  Used to derive one **shared** vertical datum across regions so a region
    with a basement isn't lifted relative to its neighbours.  Returns ``None`` if
    the file can't be parsed for it (caller mins over whatever it does get).
    """
    import json
    try:
        with open(gltf_path) as f:
            g = json.load(f)
        pos_idx = {pr["attributes"]["POSITION"]
                   for m in g.get("meshes", []) for pr in m["primitives"]}
        mins = [g["accessors"][i]["min"][1] for i in pos_idx
                if "min" in g["accessors"][i]]
        return min(mins) if mins else None
    except (OSError, ValueError, KeyError, IndexError):
        return None


def voxelize_region(gltf_path: str, region_voxels: int,
                    fallback_color=(160, 160, 160), progress: bool = True,
                    y_datum=None):
    """Voxelize one exported region's ``scene.gltf`` at the shared fixed pitch.

    Returns ``(coords, colors)`` in **region-local** Minecraft axes (x east,
    y up, z south), so X and Z indices run ~``0 .. region_voxels``: x=0 at the
    west edge, z=0 at the NORTH edge (z grows south).  The caller adds the
    region's global offset.  Surface shell only (regions are open at their
    borders, so a fill wouldn't be watertight -- and the renderer only draws
    exposed faces).

    ``y_datum`` is the shared vertical reference (source Y units) subtracted
    before gridding.  Pass the **same** datum -- the min Y across *all* regions --
    for every region so their ground planes line up; a region with a basement then
    dips *below* its neighbours' ground instead of being lifted above it.  When
    ``None`` (a lone region) it falls back to this region's own min Y.
    """
    import trimesh  # noqa: F401  (clear import error if missing)

    pitch = REGION_TILES / float(region_voxels)

    raw = voxelizer._load_raw(gltf_path)
    parts = voxelizer._extract_parts(
        raw, os.path.dirname(os.path.abspath(gltf_path)))
    mesh, face_part, merged_uv, merged_vcols = voxelizer._merge_parts(parts)

    vox = mesh.voxelized(pitch=pitch)
    points = np.asarray(vox.points, dtype=np.float64)        # (N,3) world centres
    if len(points) == 0:
        return (np.empty((0, 3), np.int64), np.empty((0, 3), np.uint8))

    colors, source, valid = voxelizer._sample_part_colors(
        mesh, face_part, merged_uv, merged_vcols, parts, points,
        fallback=fallback_color, progress=False)

    # Region-local grid indices on the *shared* pitch.  The exporter anchors a
    # region's tile (0,0) SW corner at mesh X=0, Z=0: X grows east into [0,64],
    # and -- since the exporter puts north at NEGATIVE Z -- +Z points SOUTH
    # (Z in [-64,0], so Z=0 is the region's SOUTH edge, Z=-64 its NORTH edge).
    # We keep the Minecraft convention +z = south (matching voxelizer.py and the
    # renderer's SE/SW/NW/NE labels), so zi grows with +Z: shifting by
    # REGION_TILES puts the clean NORTH edge (Z=-64) at zi=0 and the SOUTH edge
    # (Z=0) at zi=region_voxels, with +zi pointing south.  The ~2-tile border
    # bleed past the north boundary (Z < -64) lands at slightly NEGATIVE zi, into
    # the north neighbour's chunk where merge dedups it; build_store lifts the
    # whole grid by a fixed border so that bleed still stays >= 0 globally, and
    # its cross-region offset likewise grows +z toward the south (see there), so
    # intra- and inter-region z agree and stacked regions tessellate.
    inv = 1.0 / pitch
    y_ref = points[:, 1].min() if y_datum is None else float(y_datum)
    xi = np.round(points[:, 0] * inv).astype(np.int64)        # east
    yi = np.round((points[:, 1] - y_ref) * inv).astype(np.int64)  # up
    zi = np.round((points[:, 2] + REGION_TILES) * inv).astype(np.int64)  # +zi = south

    if not valid.all():
        xi, yi, zi, colors = xi[valid], yi[valid], zi[valid], colors[valid]
    if len(xi) == 0:
        return (np.empty((0, 3), np.int64), np.empty((0, 3), np.uint8))

    coords = np.empty((len(xi), 3), dtype=np.int64)
    coords[:, 0], coords[:, 1], coords[:, 2] = xi, yi, zi
    if progress:
        print(f"    {len(coords)} voxels (pitch={pitch:.4g})")
    return coords, colors


def merge_into_store(store: ChunkStore, coords: np.ndarray,
                     colors: np.ndarray) -> int:
    """Add global-indexed voxels to ``store``, binning by chunk and de-duping.

    Border bleed means two regions can touch the same chunk, so a chunk that
    already exists on disk is read back, concatenated, and de-duplicated by
    coordinate (first colour wins) before being rewritten.  Returns the number of
    newly added (post-dedup) voxels.
    """
    if len(coords) == 0:
        return 0
    chunk = store.chunk
    ckeys = np.stack([np.floor_divide(coords[:, 0], chunk),
                      np.floor_divide(coords[:, 2], chunk)], axis=1)
    added = 0
    # Group voxels by their (cx, cz) chunk.
    order = np.lexsort((ckeys[:, 1], ckeys[:, 0]))
    ckeys, coords, colors = ckeys[order], coords[order], colors[order]
    bounds = np.unique(ckeys, axis=0)
    for cx, cz in bounds:
        m = (ckeys[:, 0] == cx) & (ckeys[:, 1] == cz)
        c_new, col_new = coords[m], colors[m]
        existing = store.read_chunk(int(cx), int(cz))
        if existing is not None:
            c_old, col_old = existing
            c_all = np.concatenate([c_old.astype(np.int64), c_new])
            col_all = np.concatenate([col_old, col_new])
        else:
            c_all, col_all = c_new, col_new
        # Dedup by coordinate (first occurrence wins -> existing colour kept).
        _uniq, idx = np.unique(c_all, axis=0, return_index=True)
        store.write_chunk(int(cx), int(cz), c_all[idx], col_all[idx])
        store._cache.pop((int(cx), int(cz)), None)   # avoid stale read after rewrite
        added += len(c_all[idx]) - (0 if existing is None else len(c_old))
    return added


def _gltf_for_region(export_root: str, region_id: int) -> str:
    """Path to a region's ``scene.gltf`` under ``export_root/reg_<id>/``."""
    return os.path.join(export_root, f"reg_{region_id}", "scene.gltf")


def build_store(region_ids, export_root: str, store_dir: str,
                region_voxels: int = 500, chunk: int = 256,
                anchor=None, gltf_path_for=None,
                y_datum=None, progress: bool = True) -> ChunkStore:
    """Voxelize every region in ``region_ids`` into a shared ``ChunkStore``.

    Regions are placed on one global grid anchored near voxel 0 (the renderer's
    0-origin assumption).  ``anchor`` is ``(rx0, ry_ref)`` -- the grid's
    west/north reference (min region_x, **max** region_y); pass the **same**
    anchor (derived from the full set of regions) across calls so per-region
    builds stitch consistently.  Because +z = south, the north-most region sits
    near z=0 and regions further south get a larger +z offset.  Defaults to this
    call's own min-x/max-y, which is only correct when one call covers every
    region.  Memory stays bounded: one region is voxelized at a time, flushed to
    disk, and freed.  Re-runnable -- an existing store is appended to (regions
    already present are merged/de-duped).

    ``y_datum`` is the shared vertical reference (min source-Y across the whole
    region set) that ``voxelize_region`` subtracts, so basement regions aren't
    lifted above their neighbours (see :func:`region_ymin`).  Pass the same value
    across per-region calls; it is persisted in the store's meta and reused on
    resume so a later append stays aligned.  ``None`` leaves each region to floor
    on its own min (the pre-fix behaviour; fine for a single region).
    """
    ids = list(region_ids)
    xy = {rid: region_xy(rid) for rid in ids}
    if anchor is None:
        rx0 = min(x for x, _ in xy.values())      # west (min region_x) -> x=0
        ry_ref = max(y for _, y in xy.values())   # north (max region_y) -> min z
    else:
        rx0, ry_ref = anchor
    gltf_path_for = gltf_path_for or (
        lambda rid: _gltf_for_region(export_root, rid))

    store = ChunkStore(store_dir, pitch=REGION_TILES / float(region_voxels),
                       chunk=chunk)
    if os.path.exists(os.path.join(store_dir, "meta.json")):
        store = ChunkStore.open(store_dir)   # resume / append
    # A datum already on the store (from an earlier pass) wins, so appends align
    # with what's on disk; otherwise adopt the one passed in for this build.
    if store.y_datum is None:
        store.y_datum = None if y_datum is None else float(y_datum)
    y_datum = store.y_datum

    gmin = np.array([np.inf] * 3)
    gmax = np.array([-np.inf] * 3)
    if store.bounds is not None:
        gmin = np.minimum(gmin, store.bounds[0])
        gmax = np.maximum(gmax, store.bounds[1])

    for i, rid in enumerate(ids, 1):
        path = gltf_path_for(rid)
        if not os.path.exists(path):
            if progress:
                print(f"[{i}/{len(ids)}] region {rid}: no gltf at {path}; skipping")
            continue
        if progress:
            rx, ry = xy[rid]
            print(f"[{i}/{len(ids)}] region {rid}  (rx={rx}, ry={ry}) ...")
        coords, colors = voxelize_region(path, region_voxels, progress=progress,
                                         y_datum=y_datum)
        if len(coords) == 0:
            continue
        rx, ry = xy[rid]
        # +x = east (west ref -> 0), +z = south (north ref -> 0).  A fixed
        # one-region border keeps the north-most region's ~2-tile north-edge
        # bleed -- which voxelize_region leaves at slightly negative local z --
        # non-negative globally (the store/renderer assume >= 0 coords).
        coords[:, 0] += (rx - rx0) * region_voxels                    # east grows +x
        coords[:, 2] += (ry_ref - ry + 1) * region_voxels            # south grows +z
        merge_into_store(store, coords, colors)
        gmin = np.minimum(gmin, coords.min(axis=0))
        gmax = np.maximum(gmax, coords.max(axis=0))

    if not store.keys():
        return store
    # The renderer keys off the max corner (bounds[1]) and re-centres the screen
    # from the actual chunk coords, so a 0 min is a safe lower bound even though X
    # starts at 0 while Z/Y start a little above it (the north border, and the
    # shared y-datum sitting at or below every region's floor).  Any slack near the
    # origin is just transparent.
    store.bounds = np.array([[0, 0, 0],
                             [int(gmax[0]), int(gmax[1]), int(gmax[2])]],
                            dtype=np.int64)
    store.save_meta()
    if progress:
        print(f"Store: {len(store.keys())} chunks, "
              f"bounds {store.bounds[1].tolist()}")
    return store

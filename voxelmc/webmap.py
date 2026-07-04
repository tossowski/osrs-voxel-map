"""Turn rendered isometric views into an interactive Leaflet web map.

The Overviewer ships an interactive map (Leaflet tiles you can pan and zoom)
rather than a single flat picture, so we do the same: each isometric view is
sliced into a power-of-two tile pyramid and displayed with a self-contained
Leaflet page.  Everything is written to ``output_dir`` and opens offline -- just
open ``index.html`` (most browsers need it served over http, see the CLI hint).

Two things make this scale and feel like the Overviewer:

* **Four cardinal viewpoints.**  We tile one pyramid per direction under
  ``tiles/{dir}/{z}/{x}/{y}.png`` and the page has a rotate control to switch
  between them.  All directions share a single CRS/native zoom so a voxel is the
  same size whichever way you look.
* **Memory-bounded build.**  The native zoom is rendered straight to tiles band
  by band (see :func:`voxelmc.isometric.render_native_tiles`) and every coarser
  zoom is built by downsampling 2x2 tiles already on disk -- so a huge model is
  never held in one giant image.

Tile pyramid layout (slippy-map style)::

    output_dir/tiles/{dir}/{z}/{x}/{y}.png

At the native zoom ``Z`` the image is 1:1; each lower zoom halves it.  The viewer
uses a custom ``L.CRS.Simple`` whose ``scale(z) = 2**(z - Z)`` so that one image
pixel equals one map unit at native zoom.
"""

from __future__ import annotations

import json
import math
import os
import shutil

from PIL import Image

from . import isometric

TILE_SIZE = 256

# Leaflet assets are reused from the bundled CubicChunksMapViewer so the map
# works completely offline.
_LEAFLET_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "CubicChunksMapViewer", "overviewer_core", "data", "web_assets",
)

# 1x1 transparent PNG -- served for tiles that don't exist (e.g. a smaller
# direction inside the shared bounds) so Leaflet shows nothing instead of a
# broken-tile icon.
_BLANK_TILE = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1"
               "HAwCAAAAC0lEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==")


def _native_zoom(width: int, height: int) -> int:
    longest = max(width, height, 1)
    return max(0, math.ceil(math.log2(longest / TILE_SIZE))) if longest > TILE_SIZE else 0


def build(directions, output_dir, title: str = "Voxel Model",
          background=(0, 0, 0, 0), block_size: int = 12,
          progress: bool = True, tile_size: int = TILE_SIZE,
          jobs: int = 1, ao: bool = False, antialias: int = 1) -> str:
    """Write the interactive map for one or more directions into ``output_dir``.

    ``directions`` is a list of ``(subdir, label, model)`` tuples -- one per
    cardinal viewpoint, each a :class:`~voxelmc.voxelmodel.VoxelModel` already
    rotated to that yaw.  ``jobs`` > 1 parallelises the per-zoom downsampling.
    ``ao`` enables smooth-lighting (ambient occlusion) shading and ``antialias``
    supersamples the native tiles (see :mod:`voxelmc.isometric`).
    Returns the path to ``index.html``.
    """
    tiles_root = os.path.join(output_dir, "tiles")
    os.makedirs(tiles_root, exist_ok=True)

    # Every direction shares one CRS, so pick a native zoom big enough for the
    # largest view; smaller views simply occupy fewer tiles inside it.
    sizes = {sub: isometric.canvas_size(model, block_size)
             for sub, _label, model in directions}
    max_w = max(w for w, _h in sizes.values())
    max_h = max(h for _w, h in sizes.values())
    native = _native_zoom(max_w, max_h)

    for sub, label, model in directions:
        if progress:
            print(f"Building view '{label}' ({sub}) ...")
        dir_root = os.path.join(tiles_root, sub)
        width, height = sizes[sub]

        # Wipe any tiles from a previous build first: the renderer only writes
        # tiles, never deletes, so a re-render (smaller map, a different native
        # zoom, or a store that grew) would otherwise leave stale tiles on disk
        # that Leaflet still serves -- they appear to overlap the new ones.
        _clear_dir(dir_root)

        # Native zoom: render straight to tiles, band by band (bounded memory).
        native_dir = os.path.join(dir_root, str(native))
        isometric.render_native_tiles(
            model, native_dir, block_size=block_size, background=background,
            tile_size=tile_size, progress=progress, ao=ao, antialias=antialias)

        # Coarser zooms: downsample 2x2 tiles already on disk.
        _build_lower_zooms(dir_root, native, width, height,
                           background, tile_size, progress, jobs=jobs)

    return _finalize(output_dir, title, max_w, max_h, native,
                     [(sub, label) for sub, label, _m in directions])


def build_streaming(store, directions, output_dir, title: str = "Voxel Model",
                    background=(0, 0, 0, 0), block_size: int = 12,
                    progress: bool = True, tile_size: int = TILE_SIZE,
                    jobs: int = 1, ao: bool = False, antialias: int = 1) -> str:
    """Memory-bounded :func:`build` driven by a :class:`~voxelmc.voxelstore.ChunkStore`.

    ``directions`` is ``(subdir, label, rot_k)`` per cardinal viewpoint -- the same
    yaws as :func:`build`, but applied on the fly by the streaming renderer instead
    of materialising a rotated :class:`VoxelModel`.  Native tiles come from
    :func:`voxelmc.isometric.render_native_tiles_streaming`; the coarser zooms reuse
    the unchanged on-disk :func:`_build_lower_zooms`.  ``jobs`` > 1 renders bands
    and downsamples tiles across that many worker processes.
    """
    tiles_root = os.path.join(output_dir, "tiles")
    os.makedirs(tiles_root, exist_ok=True)

    bx1, bz1 = int(store.bounds[1][0]), int(store.bounds[1][2])
    # One coords pass per direction gives each view's tight size; share a native
    # zoom big enough for the largest (a 90-degree yaw swaps the x/z extents).
    geoms = {sub: isometric._store_screen_geometry(store, rk, block_size, bx1, bz1)
             for sub, _label, rk in directions}
    max_w = max(g["width"] for g in geoms.values())
    max_h = max(g["height"] for g in geoms.values())
    native = _native_zoom(max_w, max_h)

    for sub, label, rk in directions:
        if progress:
            print(f"Building view '{label}' ({sub}) ...")
        dir_root = os.path.join(tiles_root, sub)
        g = geoms[sub]
        # Drop stale tiles from a previous (possibly smaller/incomplete) build --
        # see the note in build(); crucial for --render-every, whose native zoom
        # grows with the map and would otherwise orphan old-zoom tiles.
        _clear_dir(dir_root)
        isometric.render_native_tiles_streaming(
            store, os.path.join(dir_root, str(native)), rot_k=rk,
            block_size=block_size, background=background, tile_size=tile_size,
            progress=progress, geom=g, jobs=jobs, ao=ao, antialias=antialias)
        _build_lower_zooms(dir_root, native, g["width"], g["height"],
                           background, tile_size, progress, jobs=jobs)

    return _finalize(output_dir, title, max_w, max_h, native,
                     [(sub, label) for sub, label, _rk in directions])


def _finalize(output_dir, title, max_w, max_h, native, sub_labels) -> str:
    """Copy the Leaflet assets and write ``index.html``; return its path."""
    _copy_leaflet_assets(output_dir)
    index_path = os.path.join(output_dir, "index.html")
    with open(index_path, "w") as f:
        f.write(_INDEX_HTML.format(
            title=title, width=max_w, height=max_h, native=native,
            blank=_BLANK_TILE,
            dirs=json.dumps([sub for sub, _l in sub_labels]),
            labels=json.dumps([label for _s, label in sub_labels]),
        ))
    return index_path


def _downsample_tile(args) -> None:
    """Build one coarse tile ``dst/{tx}/{ty}.png`` from its 2x2 children on disk.

    Self-contained (reads four files, writes one) so it can run in a worker process
    -- the unit the parallel tiler dispatches.
    """
    src, dst, tx, ty, tile_size, background = args
    quad = Image.new("RGBA", (tile_size * 2, tile_size * 2), background)
    found = False
    for cx in (0, 1):
        for cy in (0, 1):
            child = os.path.join(src, str(2 * tx + cx), f"{2 * ty + cy}.png")
            if os.path.exists(child):
                with Image.open(child) as im:
                    quad.paste(im.convert("RGBA"), (cx * tile_size, cy * tile_size))
                found = True
    if not found:
        return
    tile = quad.resize((tile_size, tile_size), Image.LANCZOS)
    if background[3] == 0 and not tile.getbbox():
        return
    col_dir = os.path.join(dst, str(tx))
    os.makedirs(col_dir, exist_ok=True)
    tile.save(os.path.join(col_dir, f"{ty}.png"))


def _build_lower_zooms(dir_root, native, width, height, background,
                       tile_size, progress, jobs: int = 1) -> None:
    """Build zoom levels ``native-1 .. 0`` by averaging 2x2 child tiles.

    Levels are inherently sequential (each averages the one above), but every tile
    within a level is independent -- with ``jobs`` > 1 the level's tiles are built
    across a process pool.  This is where a big map spends most of its "Tiling"
    time, since the coarsest-but-one level is a quarter of the whole native image.
    """
    cols = max(1, math.ceil(width / tile_size))
    rows = max(1, math.ceil(height / tile_size))
    parallel = bool(jobs and jobs > 1)

    levels = range(native - 1, -1, -1)
    if progress:
        levels = isometric._maybe_tqdm(list(levels), True, desc="Tiling", unit="zoom")

    # Levels are sequential (each averages the one above), but the tiles within a
    # level are independent.  _parallel_map dispatches them across a pool that
    # degrades gracefully on a worker death (rebuilt per level so the pool can shrink
    # if an OOM happened on the previous, larger level).
    for z in levels:
        cols = max(1, (cols + 1) // 2)
        rows = max(1, (rows + 1) // 2)
        src = os.path.join(dir_root, str(z + 1))
        dst = os.path.join(dir_root, str(z))
        tasks = [(src, dst, tx, ty, tile_size, background)
                 for tx in range(cols) for ty in range(rows)]
        if parallel and len(tasks) > 1:
            isometric._parallel_map(_downsample_tile, tasks, jobs,
                                    progress=False, desc="Tiling", unit="tile")
        else:
            for t in tasks:
                _downsample_tile(t)


def _clear_dir(path: str) -> None:
    """Remove ``path`` and its contents if it exists (a no-op otherwise).

    Used to wipe a direction's tile pyramid before re-rendering so no stale tiles
    from an earlier build survive underneath the new ones.
    """
    if os.path.isdir(path):
        shutil.rmtree(path)


def _copy_leaflet_assets(output_dir: str) -> None:
    for name in ("leaflet.js", "leaflet.css"):
        src = os.path.join(_LEAFLET_DIR, name)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(output_dir, name))


_INDEX_HTML = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>{title}</title>
  <meta name="viewport" content="initial-scale=1.0, user-scalable=no" />
  <link rel="stylesheet" href="leaflet.css" />
  <script src="leaflet.js"></script>
  <style>
    html, body, #map {{ height: 100%; margin: 0; background: #1b1b1b; }}
    .credit {{
      position: absolute; bottom: 4px; right: 6px; z-index: 1000;
      color: #aaa; font: 11px sans-serif; background: rgba(0,0,0,.4);
      padding: 1px 5px; border-radius: 3px;
    }}
    .compass {{ font: 13px sans-serif; line-height: 1; }}
    .compass button {{
      font-size: 15px; width: 26px; height: 26px; cursor: pointer;
      border: none; background: #fff; color: #222;
    }}
    .compass button:hover {{ background: #eaeaea; }}
    .compass .label {{
      display: inline-block; min-width: 34px; text-align: center;
      padding: 0 4px; font-weight: bold; vertical-align: middle;
    }}
  </style>
</head>
<body>
  <div id="map"></div>
  <div class="credit">voxelmc isometric map</div>
  <script>
    var W = {width}, H = {height}, NATIVE = {native};
    var DIRS = {dirs}, LABELS = {labels};

    // Custom CRS: one image pixel == one map unit at the native zoom level.
    var VoxelCRS = L.extend({{}}, L.CRS.Simple, {{
      transformation: new L.Transformation(1, 0, 1, 0),
      scale:    function (z) {{ return Math.pow(2, z - NATIVE); }},
      zoom:     function (s) {{ return NATIVE + Math.log(s) / Math.LN2; }},
    }});

    var bounds = [[0, 0], [H, W]];  // CRS.Simple uses [y, x]

    var map = L.map('map', {{
      crs: VoxelCRS,
      minZoom: 0,
      maxZoom: NATIVE + 4,   // allow zooming past native (upscaled)
      attributionControl: false,
      zoomControl: true,
      backgroundColor: '#1b1b1b'
    }});

    var cur = 0, layer = null;
    function showDir(i) {{
      cur = ((i % DIRS.length) + DIRS.length) % DIRS.length;
      if (layer) map.removeLayer(layer);
      layer = L.tileLayer('tiles/' + DIRS[cur] + '/{{z}}/{{x}}/{{y}}.png', {{
        tileSize: 256,
        minZoom: 0,
        maxZoom: NATIVE + 4,
        maxNativeZoom: NATIVE,
        noWrap: true,
        bounds: bounds,
        errorTileUrl: '{blank}'
      }}).addTo(map);
      var lbl = document.getElementById('dirlabel');
      if (lbl) lbl.textContent = LABELS[cur];
    }}

    // Rotate control (only useful with more than one viewpoint).
    if (DIRS.length > 1) {{
      var Compass = L.Control.extend({{
        options: {{ position: 'topright' }},
        onAdd: function () {{
          var d = L.DomUtil.create('div', 'compass leaflet-bar');
          d.innerHTML = '<button title="Rotate left (left arrow)">&#8635;</button>'
                      + '<span class="label" id="dirlabel"></span>'
                      + '<button title="Rotate right (right arrow)">&#8634;</button>';
          var b = d.getElementsByTagName('button');
          L.DomEvent.disableClickPropagation(d);
          L.DomEvent.on(b[0], 'click', function () {{ showDir(cur - 1); }});
          L.DomEvent.on(b[1], 'click', function () {{ showDir(cur + 1); }});
          return d;
        }}
      }});
      map.addControl(new Compass());
      document.addEventListener('keydown', function (e) {{
        if (e.key === 'ArrowLeft')  showDir(cur - 1);
        if (e.key === 'ArrowRight') showDir(cur + 1);
      }});
    }}

    showDir(0);
    map.fitBounds(bounds);
    map.setMaxBounds(L.latLngBounds(bounds).pad(0.5));
  </script>
</body>
</html>
"""

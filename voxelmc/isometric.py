"""Minecraft-style isometric renderer.

This renders a :class:`~voxelmc.voxelmodel.VoxelModel` straight to a Pillow image
using the same 2:1 dimetric "Overviewer look": every voxel is a cube showing its
top face plus two side faces, the top lit brightest and the sides progressively
darker.

We deliberately render directly from the voxel grid rather than driving the C
Overviewer.  It is fully self-contained (no Minecraft client, no native build)
and the output is then sliced into an interactive Leaflet tile pyramid by
:mod:`voxelmc.webmap`.

Projection (block size ``s`` pixels)::

    screen_x = (x - z) * s
    screen_y = (x + z) * (s / 2) - y * s

The view direction is the (1, 1, 1) corner, so cubes are painted back-to-front
in order of increasing ``x + y + z`` (painter's algorithm).  A cube whose +x, +y
and +z neighbours are all present is fully hidden and skipped.

Two rendering paths share the same projection and shading:

* :func:`render` builds the whole image in memory -- handy for a flat PNG of a
  modest model.
* :func:`render_native_tiles` renders straight to 256px map tiles **one
  horizontal band at a time**, so an arbitrarily large model never needs the
  full ``width x height`` canvas in memory (which is what gets the process OOM
  killed).  This is the path the interactive web map uses.
"""

from __future__ import annotations

import math
import os

import numpy as np
from PIL import Image, ImageDraw

# Per-face brightness multipliers (top, right=+x, left=+z). Matches the classic
# voxel-art / Overviewer shading where the top is fully lit.
TOP_SHADE = 1.0
RIGHT_SHADE = 0.80
LEFT_SHADE = 0.62

# Ambient-occlusion brightness by occlusion level 0..3 (0 = a corner tucked into
# a crease, darkest; 3 = fully open, unchanged).  Same "smooth lighting" idea as
# Minecraft: a face vertex is darkened by how many of the three voxels touching it
# (two edge neighbours + the diagonal) are present.  These multiply the per-face
# directional shade above, and are interpolated across the face (gouraud) so flat
# same-colour areas gain soft contact shadows at edges instead of reading flat.
AO_CURVE = (0.50, 0.70, 0.85, 1.0)
_AO_CURVE_ARR = np.array(AO_CURVE, dtype=np.float32)


def _shade(rgb, factor):
    return tuple(min(255, int(c * factor)) for c in rgb)


def _geometry(model, block_size):
    """Screen-space layout shared by every rendering path.

    Returns the per-voxel coordinate columns plus the canvas ``width``/``height``
    and the ``ox``/``oy`` offset that maps a voxel anchor to a pixel.  The cube
    footprint extends one block (``s`` px) beyond its anchor in every screen
    direction, which is folded into the extents and the padding.
    """
    coords = model.coords
    xs, ys, zs = coords[:, 0], coords[:, 1], coords[:, 2]

    s = block_size
    half = s // 2
    sx = (xs - zs) * s
    sy = (xs + zs) * half - ys * s

    sx_min = int(sx.min()) - s
    sx_max = int(sx.max()) + s
    sy_min = int(sy.min()) - s
    sy_max = int(sy.max()) + s

    pad = s
    width = (sx_max - sx_min) + 2 * pad
    height = (sy_max - sy_min) + 2 * pad
    ox = -sx_min + pad
    oy = -sy_min + pad
    return dict(xs=xs, ys=ys, zs=zs, s=s, half=half,
                ox=ox, oy=oy, width=width, height=height)


def canvas_size(model, block_size: int = 16) -> tuple[int, int]:
    """The (width, height) :func:`render` would produce, without rendering it."""
    if len(model) == 0:
        return (1, 1)
    g = _geometry(model, block_size)
    return (g["width"], g["height"])


def _draw_faces(draw, px, py, rgb, s, half, top, right, left):
    """Draw the requested visible faces of a cube anchored at ``(px, py)``.

    ``top`` / ``right`` / ``left`` say whether each camera-facing face is exposed
    (its neighbour cell empty).  Shared by every rendering path so the projection
    and shading stay identical regardless of how occlusion was determined.
    """
    def P(dx, dy, dz):
        """Project the cube corner (x+dx, y+dy, z+dz) to screen pixels."""
        return (px + (dx - dz) * s, py + (dx + dz) * half - dy * s)

    if top:                                    # top face (+y)
        draw.polygon([P(0, 1, 0), P(1, 1, 0), P(1, 1, 1), P(0, 1, 1)],
                     fill=_shade(rgb, TOP_SHADE))
    if right:                                  # right face (+x)
        draw.polygon([P(1, 0, 0), P(1, 1, 0), P(1, 1, 1), P(1, 0, 1)],
                     fill=_shade(rgb, RIGHT_SHADE))
    if left:                                   # left face (+z)
        draw.polygon([P(0, 0, 1), P(0, 1, 1), P(1, 1, 1), P(1, 0, 1)],
                     fill=_shade(rgb, LEFT_SHADE))


def _draw_cube(draw, x, y, z, rgb, px, py, s, half, occ):
    """Draw the visible faces of one cube whose anchor projects to ``(px, py)``."""
    up = (x, y + 1, z) not in occ
    right = (x + 1, y, z) not in occ
    left = (x, y, z + 1) not in occ
    if not (up or right or left):
        return  # fully occluded (all three camera-facing neighbours present)
    _draw_faces(draw, px, py, rgb, s, half, up, right, left)


# --- Ambient occlusion (smooth lighting) + anti-aliasing --------------------
#
# AO is opt-in (``ao=True``).  It renders into a NumPy RGBA buffer instead of via
# ``ImageDraw`` because each face is gouraud-shaded (a brightness gradient between
# its four corners), which PIL's flat polygon fill can't do.  Anti-aliasing
# (``antialias=k``) is orthogonal: every path draws into a ``k``x-larger surface
# and downsamples with LANCZOS, so it works with or without AO.  When both are off
# the original fast ``ImageDraw`` path is used unchanged (byte-identical output).


def _pack_occupancy(coords):
    """Pack integer voxel coords into a sorted int64 key array for neighbour tests.

    Returns ``(keys, sy_stride, sz_stride)`` where a cell ``(x, y, z)`` packs to
    ``(x * sy_stride + y) * sz_stride + z``.  The strides leave a +1 margin on
    every axis so a neighbour query one step outside the model can never alias a
    real occupied cell (it lands on an out-of-range coordinate, absent from the
    set).  Coords must be non-negative (VoxelModel shifts to the origin).
    """
    mx = int(coords[:, 0].max()); my = int(coords[:, 1].max()); mz = int(coords[:, 2].max())
    return _pack_occupancy_strides(coords, my + 2, mz + 2)


def _pack_occupancy_strides(coords, sy_stride, sz_stride):
    """Like :func:`_pack_occupancy` but with strides supplied (streaming reuses its
    own plan strides so neighbour packing matches the local occupancy set)."""
    keys = ((coords[:, 0].astype(np.int64) * sy_stride + coords[:, 1])
            * sz_stride + coords[:, 2])
    return np.unique(keys), sy_stride, sz_stride


# For each visible face, the four vertices in the same order as the polygon in
# _draw_faces, each as the three neighbour offsets whose presence darkens it:
# (side_a, side_b, corner).  Offsets are in the layer just outside the face.
_AO_FACE_OFFSETS = {
    "top": [   # +y face, corners (dx,dz) = (0,0),(1,0),(1,1),(0,1)
        ((-1, 1, 0), (0, 1, -1), (-1, 1, -1)),
        ((1, 1, 0), (0, 1, -1), (1, 1, -1)),
        ((1, 1, 0), (0, 1, 1), (1, 1, 1)),
        ((-1, 1, 0), (0, 1, 1), (-1, 1, 1)),
    ],
    "right": [  # +x face, corners (dy,dz) = (0,0),(1,0),(1,1),(0,1)
        ((1, -1, 0), (1, 0, -1), (1, -1, -1)),
        ((1, 1, 0), (1, 0, -1), (1, 1, -1)),
        ((1, 1, 0), (1, 0, 1), (1, 1, 1)),
        ((1, -1, 0), (1, 0, 1), (1, -1, 1)),
    ],
    "left": [   # +z face, corners (dx,dy) = (0,0),(0,1),(1,1),(1,0)
        ((-1, 0, 1), (0, -1, 1), (-1, -1, 1)),
        ((-1, 0, 1), (0, 1, 1), (-1, 1, 1)),
        ((1, 0, 1), (0, 1, 1), (1, 1, 1)),
        ((1, 0, 1), (0, -1, 1), (1, -1, 1)),
    ],
}


def _ao_face_brightness(sub, keys, sy_stride, sz_stride):
    """Per-vertex AO brightness for the three visible faces of each voxel in ``sub``.

    ``sub`` is an ``(K, 3)`` int array of voxel coords; ``keys`` the packed
    occupancy set.  Returns ``(top, right, left)`` each ``(K, 4)`` float arrays of
    brightness multipliers (already folded with the per-face directional shade),
    matching the four-corner order of :func:`_draw_faces`.
    """
    cache: dict = {}

    def present(off):
        if off not in cache:
            key = (((sub[:, 0] + off[0]).astype(np.int64) * sy_stride
                    + (sub[:, 1] + off[1])) * sz_stride + (sub[:, 2] + off[2]))
            cache[off] = np.isin(key, keys)
        return cache[off]

    def vertex(sa, sb, cor):
        a = present(sa); b = present(sb); c = present(cor)
        level = np.where(a & b, 0, 3 - a.astype(np.int8) - b.astype(np.int8)
                         - c.astype(np.int8))
        return _AO_CURVE_ARR[level]

    out = {}
    for face, verts in _AO_FACE_OFFSETS.items():
        out[face] = np.stack([vertex(*v) for v in verts], axis=1)
    out["top"] *= TOP_SHADE
    out["right"] *= RIGHT_SHADE
    out["left"] *= LEFT_SHADE
    return out["top"], out["right"], out["left"]


def _gouraud_face(buf, pts, rgb, bvals):
    """Rasterise one parallelogram face with per-corner brightness into ``buf``.

    ``buf`` is an ``(H, W, 4)`` uint8 array; ``pts`` the four corner pixel
    coordinates in the polygon order of :func:`_draw_faces`; ``bvals`` the matching
    four brightness multipliers.  A cube face projects to a parallelogram, so the
    corner->pixel map is affine and invertible: we solve each pixel's ``(u, v)``
    face coordinate and bilinearly interpolate brightness, giving a smooth gradient.
    Corners are nudged ~0.5px outward so adjacent faces meet without a seam; opaque
    back-to-front compositing (the caller draws in painter order) covers overlaps.
    """
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = pts
    cx = (x0 + x1 + x2 + x3) * 0.25
    cy = (y0 + y1 + y2 + y3) * 0.25
    pad = 0.5

    def out(px, py):
        dx, dy = px - cx, py - cy
        d = math.hypot(dx, dy)
        if d < 1e-9:
            return px, py
        return px + dx / d * pad, py + dy / d * pad

    (x0, y0) = out(x0, y0); (x1, y1) = out(x1, y1)
    (x2, y2) = out(x2, y2); (x3, y3) = out(x3, y3)

    H, W = buf.shape[0], buf.shape[1]
    minx = max(0, int(math.floor(min(x0, x1, x2, x3))))
    maxx = min(W, int(math.ceil(max(x0, x1, x2, x3))))
    miny = max(0, int(math.floor(min(y0, y1, y2, y3))))
    maxy = min(H, int(math.ceil(max(y0, y1, y2, y3))))
    if maxx <= minx or maxy <= miny:
        return

    ax, ay = x1 - x0, y1 - y0    # u axis (corner0 -> corner1)
    bx, by = x3 - x0, y3 - y0    # v axis (corner0 -> corner3)
    det = ax * by - ay * bx
    if abs(det) < 1e-9:
        return
    inv = 1.0 / det

    yy, xx = np.mgrid[miny:maxy, minx:maxx]
    dx = (xx + 0.5) - x0
    dy = (yy + 0.5) - y0
    u = (dx * by - dy * bx) * inv
    v = (-dx * ay + dy * ax) * inv
    mask = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
    if not mask.any():
        return

    b0, b1, b2, b3 = bvals
    bright = ((1 - u) * (1 - v) * b0 + u * (1 - v) * b1
              + u * v * b2 + (1 - u) * v * b3)
    region = buf[miny:maxy, minx:maxx]
    for ch in range(3):
        col = np.clip(rgb[ch] * bright, 0, 255).astype(np.uint8)
        region[..., ch] = np.where(mask, col, region[..., ch])
    region[..., 3] = np.where(mask, 255, region[..., 3])


def _paint_ao(buf, sub, colors, keys, sy_stride, sz_stride, s, half, aa, px, py):
    """Draw voxels ``sub`` into RGBA buffer ``buf`` with gouraud AO shading.

    ``px``/``py`` are the per-voxel screen anchors in the buffer's *base* pixel
    space (streaming passes band-local ``py``); everything is scaled by ``aa`` for
    supersampling here.  Face exposure and per-vertex AO both come from the packed
    occupancy ``keys`` (the same local set the flat streaming path uses), so a
    hidden face is skipped and a creased corner is darkened.
    """
    if len(sub) == 0:
        return

    def exposed(off):
        key = (((sub[:, 0] + off[0]).astype(np.int64) * sy_stride
                + (sub[:, 1] + off[1])) * sz_stride + (sub[:, 2] + off[2]))
        return ~np.isin(key, keys)

    up = exposed((0, 1, 0)); right = exposed((1, 0, 0)); left = exposed((0, 0, 1))
    top_b, right_b, left_b = _ao_face_brightness(sub, keys, sy_stride, sz_stride)

    S = s * aa
    Hf = half * aa
    order = np.argsort(sub[:, 0] + sub[:, 1] + sub[:, 2], kind="stable")
    for j in order:
        u_, r_, l_ = bool(up[j]), bool(right[j]), bool(left[j])
        if not (u_ or r_ or l_):
            continue
        X = float(px[j]) * aa
        Y = float(py[j]) * aa
        rgb = (int(colors[j, 0]), int(colors[j, 1]), int(colors[j, 2]))

        def P(dx, dy, dz):
            return (X + (dx - dz) * S, Y + (dx + dz) * Hf - dy * S)

        if u_:
            _gouraud_face(buf, [P(0, 1, 0), P(1, 1, 0), P(1, 1, 1), P(0, 1, 1)],
                          rgb, top_b[j])
        if r_:
            _gouraud_face(buf, [P(1, 0, 0), P(1, 1, 0), P(1, 1, 1), P(1, 0, 1)],
                          rgb, right_b[j])
        if l_:
            _gouraud_face(buf, [P(0, 0, 1), P(0, 1, 1), P(1, 1, 1), P(1, 0, 1)],
                          rgb, left_b[j])


def _new_buffer(width, height, background):
    """A fresh ``(height, width, 4)`` uint8 RGBA buffer filled with ``background``."""
    buf = np.empty((height, width, 4), dtype=np.uint8)
    buf[:, :] = background
    return buf


def _downscale(img, aa, size):
    """LANCZOS-downsample a supersampled image back to ``size`` (no-op if aa==1)."""
    if aa <= 1:
        return img
    return img.resize(size, Image.LANCZOS)


def render(model, block_size: int = 16, background=(0, 0, 0, 0),
           progress: bool = True, ao: bool = False,
           antialias: int = 1) -> Image.Image:
    """Render ``model`` to an RGBA :class:`PIL.Image.Image`.

    block_size : pixel width of a single cube. 16 looks like vanilla textures.
    background : RGBA fill (default fully transparent).
    ao         : smooth-lighting (ambient occlusion) shading (see :func:`_paint_ao`).
    antialias  : supersample factor; ``k`` renders at ``k``x and downsamples.

    Builds the whole canvas in memory; for very large models prefer
    :func:`render_native_tiles`, which the web map uses.
    """
    if len(model) == 0:
        return Image.new("RGBA", (1, 1), background)

    g = _geometry(model, block_size)
    xs, ys, zs = g["xs"], g["ys"], g["zs"]
    s, half, ox, oy = g["s"], g["half"], g["ox"], g["oy"]
    width, height = g["width"], g["height"]
    colors = model.colors
    aa = max(1, int(antialias))

    if ao:
        coords = model.coords
        keys, syst, szst = _pack_occupancy(coords)
        buf = _new_buffer(width * aa, height * aa, background)
        px = (xs - zs) * s + ox
        py = (xs + zs) * half - ys * s + oy
        _paint_ao(buf, coords, colors, keys, syst, szst, s, half, aa, px, py)
        return _downscale(Image.fromarray(buf, "RGBA"), aa, (width, height))

    occ = model.occupancy()
    img = Image.new("RGBA", (width * aa, height * aa), background)
    draw = ImageDraw.Draw(img)

    # Painter's order: back (small x+y+z) to front.
    order = np.argsort(xs + ys + zs, kind="stable")
    it = _maybe_tqdm(order, progress, desc="Rendering", unit="vox")

    for i in it:
        x, y, z = int(xs[i]), int(ys[i]), int(zs[i])
        rgb = tuple(int(c) for c in colors[i])
        px = ((x - z) * s + ox) * aa
        py = ((x + z) * half - y * s + oy) * aa
        _draw_cube(draw, x, y, z, rgb, px, py, s * aa, half * aa, occ)

    return _downscale(img, aa, (width, height))


def render_native_tiles(model, tile_dir, block_size: int = 12,
                        background=(0, 0, 0, 0), tile_size: int = 256,
                        progress: bool = True, ao: bool = False,
                        antialias: int = 1) -> tuple[int, int]:
    """Render the full-resolution isometric image straight into map tiles.

    Tiles are written as ``tile_dir/{tx}/{ty}.png`` (256px each).  The image is
    produced one ``tile_size``-tall horizontal band at a time, so peak memory is
    a single ``width x tile_size`` band rather than the entire ``width x height``
    canvas -- this is what keeps a huge model from being OOM killed.  ``ao`` and
    ``antialias`` behave as in :func:`render` (a supersampled band costs
    ``antialias``x2 memory, still bounded).

    Returns the full ``(width, height)`` of the native image.
    """
    if len(model) == 0:
        return (1, 1)

    g = _geometry(model, block_size)
    xs, ys, zs = g["xs"], g["ys"], g["zs"]
    s, half, ox, oy = g["s"], g["half"], g["ox"], g["oy"]
    width, height = g["width"], g["height"]
    occ = model.occupancy()
    colors = model.colors
    aa = max(1, int(antialias))
    coords_o = None
    if ao:
        keys, syst, szst = _pack_occupancy(model.coords)

    # Sort once into painter's order so every band draws back-to-front simply by
    # walking its selected voxels in array order.
    order = np.argsort(xs + ys + zs, kind="stable")
    xs_o, ys_o, zs_o = xs[order], ys[order], zs[order]
    col_o = colors[order]
    if ao:
        coords_o = np.stack([xs_o, ys_o, zs_o], axis=1)
    px = (xs_o - zs_o) * s + ox
    py = (xs_o + zs_o) * half - ys_o * s + oy
    # A cube's footprint reaches one block above/below its anchor projection.
    top = py - s
    bot = py + s

    cols = max(1, math.ceil(width / tile_size))
    rows = max(1, math.ceil(height / tile_size))

    bands = _maybe_tqdm(range(rows), progress, desc="Rendering", unit="band")

    for ty in bands:
        y0 = ty * tile_size
        y1 = y0 + tile_size
        # Voxels whose footprint touches this band (note: a cube straddling a
        # boundary is drawn in both bands and clipped by each band's crop).
        sel = np.nonzero((bot >= y0) & (top < y1))[0]
        if len(sel) == 0:
            continue

        if ao:
            buf = _new_buffer(width * aa, tile_size * aa, background)
            _paint_ao(buf, coords_o[sel], col_o[sel], keys, syst, szst, s, half,
                      aa, px[sel], py[sel] - y0)
            band = Image.fromarray(buf, "RGBA")
        else:
            band = Image.new("RGBA", (width * aa, tile_size * aa), background)
            draw = ImageDraw.Draw(band)
            for i in sel:
                x, y, z = int(xs_o[i]), int(ys_o[i]), int(zs_o[i])
                rgb = (int(col_o[i, 0]), int(col_o[i, 1]), int(col_o[i, 2]))
                _draw_cube(draw, x, y, z, rgb, float(px[i]) * aa,
                           float(py[i] - y0) * aa, s * aa, half * aa, occ)
        band = _downscale(band, aa, (width, tile_size))

        # Slice the band into its row of tiles (crop pads past the edge with
        # transparency, matching the pyramid's expectations).
        for tx in range(cols):
            x0 = tx * tile_size
            tile = band.crop((x0, 0, x0 + tile_size, tile_size))
            if background[3] == 0 and not tile.getbbox():
                continue  # nothing drawn here
            col_dir = os.path.join(tile_dir, str(tx))
            os.makedirs(col_dir, exist_ok=True)
            tile.save(os.path.join(col_dir, f"{ty}.png"))

    return (width, height)


def _rotate_coords(coords, k, bx1, bz1):
    """Yaw voxel coords ``k*90`` deg about the up axis, re-shifted to the origin.

    Same transform as :meth:`VoxelModel.rotated` followed by the origin shift, but
    expressed in closed form against the global maxima ``bx1`` (x) / ``bz1`` (z) so
    a chunk can be rotated in isolation and still line up with every other chunk.
    """
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    if k % 4 == 0:
        rx, rz = x, z
    elif k % 4 == 1:
        rx, rz = z, bx1 - x
    elif k % 4 == 2:
        rx, rz = bx1 - x, bz1 - z
    else:
        rx, rz = bz1 - z, x
    return np.stack([rx, y, rz], axis=1)


def _rotated_box(k, x1, z1, bx1, bz1):
    """Rotated (rx_min, rx_max, rz_min, rz_max) for an x in [0,x1], z in [0,z1] box."""
    if k % 4 == 0:
        return 0, x1, 0, z1
    if k % 4 == 1:
        return 0, z1, bx1 - x1, bx1
    if k % 4 == 2:
        return bx1 - x1, bx1, bz1 - z1, bz1
    return bz1 - z1, bz1, 0, x1


def _store_screen_geometry(store, rot_k, block_size, bx1, bz1):
    """Tight screen layout for a yaw, from a single coords-only pass over chunks.

    Matches :func:`_geometry` exactly (same extents + padding), but never holds
    more than one chunk's coordinates -- so the canvas is as tight as the
    in-memory render instead of padded out to the bounding-box corners.
    """
    s = block_size
    half = s // 2
    sx_min = sy_min = math.inf
    sx_max = sy_max = -math.inf
    for cx, cz in store.keys():
        data = store.read_chunk(cx, cz)
        if data is None:
            continue
        rc = _rotate_coords(data[0], rot_k, bx1, bz1)
        sx = (rc[:, 0] - rc[:, 2]) * s
        sy = (rc[:, 0] + rc[:, 2]) * half - rc[:, 1] * s
        sx_min = min(sx_min, sx.min()); sx_max = max(sx_max, sx.max())
        sy_min = min(sy_min, sy.min()); sy_max = max(sy_max, sy.max())
    if sx_min is math.inf:
        return dict(s=s, half=half, ox=s, oy=s, width=1, height=1)
    sx_min = int(sx_min) - s; sx_max = int(sx_max) + s
    sy_min = int(sy_min) - s; sy_max = int(sy_max) + s
    pad = s
    return dict(s=s, half=half, ox=-sx_min + pad, oy=-sy_min + pad,
                width=(sx_max - sx_min) + 2 * pad,
                height=(sy_max - sy_min) + 2 * pad)


def _streaming_plan(store, rot_k, block_size, tile_size, geom):
    """Per-yaw render plan shared by every band: geometry, strides, chunk spans.

    Everything that's constant across bands is computed once here so a band (and a
    worker process rebuilding the plan) only does its own slice of work.  Returns a
    picklable dict; ``geom`` is the :func:`_store_screen_geometry` it used, so a
    worker can be handed it back and skip the (whole-store) coords pass.
    """
    bx1 = int(store.bounds[1][0])
    by1 = int(store.bounds[1][1])
    bz1 = int(store.bounds[1][2])
    rz1 = bz1 if rot_k % 2 == 0 else bx1   # z extent after the yaw
    ry1 = by1

    g = geom if geom is not None else _store_screen_geometry(
        store, rot_k, block_size, bx1, bz1)
    s, half, ox, oy = g["s"], g["half"], g["ox"], g["oy"]
    width, height = g["width"], g["height"]

    # Pack (rx,ry,rz) -> one int key for vectorised neighbour tests.
    sy_stride = ry1 + 2
    sz_stride = rz1 + 2

    chunk = store.chunk
    # Precompute each chunk's vertical screen-span so a band can pick its chunks.
    chunk_spans = []
    for (cx, cz) in store.keys():
        x0 = min(cx * chunk, bx1)
        z0 = min(cz * chunk, bz1)
        x1 = min(x0 + chunk, bx1)
        z1 = min(z0 + chunk, bz1)
        rxmin, rxmax, rzmin, rzmax = _rotated_box(rot_k, x1, z1, bx1, bz1)
        # also fold in this box's own min corner contributions
        rxmin2, _a, rzmin2, _b = _rotated_box(rot_k, x0, z0, bx1, bz1)
        rxmn = min(rxmin, rxmin2, rxmax)
        rzmn = min(rzmin, rzmin2, rzmax)
        rxmx = max(rxmin, rxmin2, rxmax)
        rzmx = max(rzmin, rzmin2, rzmax)
        py_max = (rxmx + rzmx) * half + oy + s
        py_min = (rxmn + rzmn) * half - ry1 * s + oy - s
        chunk_spans.append((cx, cz, py_min, py_max))

    cols = max(1, math.ceil(width / tile_size))
    rows = max(1, math.ceil(height / tile_size))
    return dict(geom=g, width=width, height=height, cols=cols, rows=rows,
                s=s, half=half, ox=ox, oy=oy, sy_stride=sy_stride,
                sz_stride=sz_stride, ry1=ry1, bx1=bx1, bz1=bz1, rot_k=rot_k,
                chunk_spans=chunk_spans)


def _render_streaming_band(store, plan, tile_dir, background, tile_size, ty,
                           ao=False, aa=1):
    """Render and write one ``tile_size``-tall band of native tiles.

    Independent of every other band (it reads only the chunks its band touches and
    writes only row ``ty`` of tiles), so bands can run serially or across processes
    with byte-identical output -- a cube straddling a band boundary is drawn into
    both bands and clipped by each crop regardless of order.  ``ao`` gouraud-shades
    with the local occupancy set; ``aa`` supersamples the band before it is sliced.
    """
    chunk_spans = plan["chunk_spans"]
    sy_stride, sz_stride = plan["sy_stride"], plan["sz_stride"]
    s, half, ox, oy = plan["s"], plan["half"], plan["ox"], plan["oy"]
    width, cols = plan["width"], plan["cols"]
    bx1, bz1, rot_k = plan["bx1"], plan["bz1"], plan["rot_k"]

    y0 = ty * tile_size
    y1 = y0 + tile_size
    sel = [(cx, cz) for (cx, cz, p0, p1) in chunk_spans if p1 >= y0 and p0 < y1]
    if not sel:
        return

    cs, cols_rgb = [], []
    for cx, cz in sel:
        data = store.read_chunk(cx, cz)
        if data is None:
            continue
        coords, colors = data
        cs.append(_rotate_coords(coords, rot_k, bx1, bz1))
        cols_rgb.append(colors)
    if not cs:
        return
    rc = np.concatenate(cs)
    rcol = np.concatenate(cols_rgb)

    keys_all = np.unique(                                     # neighbour lookup set
        (rc[:, 0].astype(np.int64) * sy_stride + rc[:, 1]) * sz_stride + rc[:, 2])
    px = (rc[:, 0] - rc[:, 2]) * s + ox
    py = (rc[:, 0] + rc[:, 2]) * half - rc[:, 1] * s + oy
    touch = ((py + s) >= y0) & ((py - s) < y1)
    idx = np.nonzero(touch)[0]
    if len(idx) == 0:
        return
    sub = rc[idx]
    if ao:
        buf = _new_buffer(width * aa, tile_size * aa, background)
        _paint_ao(buf, sub, rcol[idx], keys_all, sy_stride, sz_stride, s, half,
                  aa, px[idx], py[idx] - y0)
        band = Image.fromarray(buf, "RGBA")
    else:
        kx = ((sub[:, 0] + 1) * sy_stride + sub[:, 1]) * sz_stride + sub[:, 2]
        kyu = (sub[:, 0] * sy_stride + (sub[:, 1] + 1)) * sz_stride + sub[:, 2]
        kz = (sub[:, 0] * sy_stride + sub[:, 1]) * sz_stride + (sub[:, 2] + 1)
        pres_x = np.isin(kx, keys_all)
        pres_y = np.isin(kyu, keys_all)
        pres_z = np.isin(kz, keys_all)
        order = np.argsort(sub[:, 0] + sub[:, 1] + sub[:, 2], kind="stable")

        band = Image.new("RGBA", (width * aa, tile_size * aa), background)
        draw = ImageDraw.Draw(band)
        for j in order:
            if pres_x[j] and pres_y[j] and pres_z[j]:
                continue
            gi = idx[j]
            rgb = (int(rcol[gi, 0]), int(rcol[gi, 1]), int(rcol[gi, 2]))
            _draw_faces(draw, float(px[gi]) * aa, float(py[gi] - y0) * aa, rgb,
                        s * aa, half * aa, not pres_y[j], not pres_x[j], not pres_z[j])
    band = _downscale(band, aa, (width, tile_size))

    for tx in range(cols):
        x0t = tx * tile_size
        tile = band.crop((x0t, 0, x0t + tile_size, tile_size))
        if background[3] == 0 and not tile.getbbox():
            continue
        col_dir = os.path.join(tile_dir, str(tx))
        os.makedirs(col_dir, exist_ok=True)
        tile.save(os.path.join(col_dir, f"{ty}.png"))


# Per-worker state for the parallel band renderer (set once per process by the
# pool initializer, so each task only ships an integer band index).
_BAND_WORKER: dict = {}


def _band_worker_init(store_root, cache_size, rot_k, block_size, tile_size,
                      geom, tile_dir, background, ao, aa):
    # Cap native thread pools so N band workers don't oversubscribe CPU/memory.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, "1")
    from .voxelstore import ChunkStore
    store = ChunkStore.open(store_root, cache_size=cache_size)
    _BAND_WORKER.update(
        store=store, tile_dir=tile_dir, background=background, tile_size=tile_size,
        ao=ao, aa=aa,
        plan=_streaming_plan(store, rot_k, block_size, tile_size, geom))


def _band_worker_task(ty):
    w = _BAND_WORKER
    _render_streaming_band(w["store"], w["plan"], w["tile_dir"],
                           w["background"], w["tile_size"], ty, w["ao"], w["aa"])
    return ty


def render_native_tiles_streaming(store, tile_dir, rot_k: int = 0,
                                  block_size: int = 12, background=(0, 0, 0, 0),
                                  tile_size: int = 256, progress: bool = True,
                                  geom=None, jobs: int = 1, ao: bool = False,
                                  antialias: int = 1):
    """Render native-zoom tiles for one yaw straight from a chunk store.

    The memory-bounded analogue of :func:`render_native_tiles`: instead of holding
    every voxel and a global occupancy set, it walks the image one ``tile_size``
    band at a time and, for each band, loads only the chunks whose footprint
    crosses it (rotating their coords by ``rot_k`` on the fly).  Face culling uses a
    *local* occupancy built from just those chunks; back-to-front compositing means
    any over-drawn seam face is later painted over.  Returns ``(width, height)``.

    ``geom`` may be a precomputed :func:`_store_screen_geometry` dict (the web map
    needs the size up front to pick a shared native zoom, so it passes it back in
    to avoid a second coords pass).  ``jobs`` > 1 renders bands across that many
    worker processes (each re-opens the store and renders its own bands -- bounded
    memory is preserved, just multiplied by the worker count); the output is
    byte-identical to the serial path.  ``ao`` and ``antialias`` match
    :func:`render_native_tiles` and propagate to every worker.
    """
    aa = max(1, int(antialias))
    plan = _streaming_plan(store, rot_k, block_size, tile_size, geom)
    width, height, rows = plan["width"], plan["height"], plan["rows"]
    if width <= 1 or height <= 1:
        return (1, 1)

    if jobs and jobs > 1 and rows > 1:
        _parallel_map(
            _band_worker_task, range(rows), jobs,
            initializer=_band_worker_init,
            initargs=(store.root, store._cache_max, rot_k, block_size, tile_size,
                      plan["geom"], tile_dir, background, ao, aa),
            progress=progress, desc="Rendering", unit="band", total=rows)
    else:
        bands = _maybe_tqdm(range(rows), progress, desc="Rendering", unit="band")
        for ty in bands:
            _render_streaming_band(store, plan, tile_dir, background, tile_size,
                                   ty, ao, aa)

    return (width, height)


def _maybe_tqdm(iterable, progress, **kw):
    if not progress:
        return iterable
    try:
        from tqdm import tqdm
        return tqdm(iterable, **kw)
    except ImportError:
        return iterable


def _parallel_map(func, items, jobs, initializer=None, initargs=(),
                  progress=True, desc="", unit="", total=None):
    """Run ``func`` over ``items`` across ``jobs`` workers, surviving a worker death.

    Used by the band renderer and the downsampler.  Each task's effect is a durable
    file write (a rendered band's row of tiles, or one downsampled tile), so items
    are independent and idempotent.  If a worker is terminated abruptly -- typically
    the OS OOM killer when too many large bands render at once -- the pool breaks; we
    keep every item that already finished and retry the rest with **half** the
    workers, down to in-process serial.  So a big map always completes at the most
    parallelism the machine can sustain, byte-identical to the serial path (each
    item is written by exactly one task).
    """
    import warnings
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool

    items = list(items)
    if not items:
        return
    grand_total = len(items) if total is None else total
    noun = unit or "item"

    bar = None
    if progress:
        try:
            from tqdm import tqdm
            bar = tqdm(total=grand_total, desc=desc, unit=noun)
        except ImportError:
            bar = None

    pending = list(enumerate(items))  # [(original_index, item), ...]
    n_jobs = jobs
    while pending:
        if n_jobs <= 1:
            # In-process serial finish (also primes the worker-state initializer
            # for funcs that read it from a module global, e.g. the band renderer).
            if initializer is not None:
                initializer(*initargs)
            for _idx, it in pending:
                func(it)
                if bar is not None:
                    bar.update(1)
            break

        done: set = set()
        broke = False
        with ProcessPoolExecutor(max_workers=n_jobs, initializer=initializer,
                                 initargs=initargs) as ex:
            futmap = {ex.submit(func, it): idx for idx, it in pending}
            try:
                for fut in as_completed(futmap):
                    fut.result()
                    done.add(futmap[fut])
                    if bar is not None:
                        bar.update(1)
            except BrokenProcessPool:
                broke = True
        if not broke:
            break

        pending = [(idx, it) for idx, it in pending if idx not in done]
        next_jobs = n_jobs // 2
        label = (desc or "render").lower()
        where = "a smaller --block-size" if "render" in label else "fewer --jobs"
        warnings.warn(
            f"A {label} worker died (likely out of memory with {n_jobs} workers); "
            f"retrying the remaining {len(pending)} of {grand_total} {noun}(s) with "
            f"{max(1, next_jobs)} worker(s). Pass -j {max(1, next_jobs)} (or "
            f"{where}) to avoid this next time.", stacklevel=2)
        if progress:
            print(f"  worker died; retrying {len(pending)} {noun}(s) with "
                  f"{max(1, next_jobs)} worker(s) ...")
        n_jobs = next_jobs

    if bar is not None:
        bar.close()

"""Voxelize a textured 3D model into a :class:`~voxelmc.voxelmodel.VoxelModel`.

This replaces the old Blender (``bpy``) script with `trimesh`, so any common
format trimesh can read works: ``.obj`` (+ ``.mtl`` + texture), ``.glb``/``.gltf``,
``.ply`` (vertex colours), ``.stl`` (no colour), ``.off``, ``.3mf``, ``.dae``
(Collada, needs ``pycollada``), etc.  Formats trimesh can't read natively --
notably ``.fbx``, ``.3ds``, ``.x3d``, ``.blend`` -- are loaded through Assimp
(``pip install pyassimp`` plus the system ``assimp`` library) when available.

Steps:
    1. Load the model and flatten it into a list of textured *parts* (each
       sub-mesh keeps its own UVs + texture; we never merge images into an
       atlas, which would scramble colours).  For each part the true albedo is
       resolved by material name from a sibling ``<material>_Alb*.png`` when
       present, because Assimp's FBX->glTF conversion often attaches the wrong
       map (e.g. ambient occlusion) as the base colour.
    2. Surface-voxelize the combined geometry at a pitch chosen so the longest
       side is ``max_dim`` voxels (the user's "size / scale" knob), then
       optionally fill the interior.
    3. For every voxel centre, find the nearest surface point; the part that
       triangle belongs to supplies the colour -- per-texel from its texture
       (so small features like eyes survive), else its vertex colours, else a
       flat grey fallback (with a warning).
    4. Re-axis to Minecraft's Y-up convention (optionally flipping up) and
       return a VoxelModel.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import warnings

import numpy as np

from .voxelmodel import VoxelModel

# Formats trimesh reads natively without any extra Python package.
_NATIVE_EXTS = {
    ".obj", ".glb", ".gltf", ".ply", ".stl", ".off", ".3mf", ".3dxml",
    ".xyz", ".xaml", ".ctm", ".step", ".stp",
}
# Some exporters (notably the OSRS Environment Exporter) bake a pure-black
# vertex colour (HSL lightness 0 -> RGB ~0) onto opaque, untextured faces --
# e.g. roof faces that should carry the roof colour -- which sample as solid
# black voxels ("random black rectangles").  A voxel whose vertex-colour sample
# is at/below this per-channel value is treated as "no valid colour" and dropped
# (see _sample_part_colors).  The artifact clusters at max-channel < 4; 12 keeps
# a safe margin below the continuum of legitimately dark opaque colours.
_BLACK_VCOL_MAX = 12
# Formats that need a specific optional dependency, mapped to install hints.
_EXT_DEPS = {
    ".dae": "pycollada (pip install pycollada)",
    ".zae": "pycollada (pip install pycollada)",
}
# Formats trimesh can't read on its own; we route these through Assimp.
_ASSIMP_EXTS = {
    ".fbx", ".3ds", ".ase", ".x3d", ".x", ".blend", ".lwo", ".lws",
    ".ms3d", ".md2", ".md3", ".md5", ".dxf", ".ac", ".ifc", ".gltf2",
}
_ASSIMP_HINT = ("Assimp -- install the 'assimp' command-line tool (e.g. "
                "'apt install assimp-utils' / 'brew install assimp'), or the "
                "Python binding 'pip install pyassimp' plus the system assimp library")


def _load_with_assimp_cli(path: str):
    """Convert ``path`` to glTF with the ``assimp`` CLI, then load it.

    Preferred over the pyassimp Python binding: the CLI is far more robust (the
    binding is brittle across assimp versions) and a glTF/GLB intermediate keeps
    UVs and materials.  We write the temp ``.glb`` *beside the source file* so
    its relative external-texture references (e.g. ``mBody_Alb.png``) resolve.
    """
    import trimesh

    exe = shutil.which("assimp")
    if exe is None:
        return None  # signal "CLI unavailable" so the caller can try pyassimp

    src_dir = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp_glb = tempfile.mkstemp(suffix=".glb", prefix="_voxelmc_", dir=src_dir)
    os.close(fd)
    try:
        proc = subprocess.run(
            [exe, "export", path, tmp_glb],
            capture_output=True, text=True,
        )
        if proc.returncode != 0 or not os.path.getsize(tmp_glb):
            msg = (proc.stderr or proc.stdout or "").strip()
            raise ValueError(
                f"assimp could not convert {os.path.basename(path)}: {msg}"
            )
        return trimesh.load(tmp_glb, process=False)
    finally:
        try:
            os.remove(tmp_glb)
        except OSError:
            pass


def _index_albedo_files(model_dir):
    """Recursively index every ``<stem>_Alb*.png`` under ``model_dir``.

    Returns ``{stem_lower: [full_path, ...]}``.  We walk subdirectories because
    asset rips don't agree on layout: some drop the maps beside the model
    (Isabelle), others tuck them into ``Textures/`` and even per-outfit
    subfolders (``Textures/Clothing/OuterL/mTops_Alb.png``).  Scanning only the
    model's own directory misses those entirely, which is why such models came
    out untextured (flat grey).
    """
    if not model_dir or not os.path.isdir(model_dir):
        return {}
    index = {}
    for root, _dirs, files in os.walk(model_dir):
        for fn in files:
            low = fn.lower()
            if not low.endswith(".png") or "_alb" not in low:
                continue
            stem = low.split("_alb", 1)[0]    # 'mbody_alb.0.png' -> 'mbody'
            index.setdefault(stem, []).append(os.path.join(root, fn))
    return index


def _albedo_for_material(mat_name, albedo_index):
    """Pick the best ``<material>_Alb*.png`` albedo for ``mat_name``.

    Asset rips (and Assimp's FBX->glTF conversion in particular) frequently
    attach the *wrong* image as the base colour -- e.g. an ambient-occlusion or
    curvature map -- which washes everything out.  When the textures follow the
    common ``<material>_<channel>.png`` convention (``mBody_Alb.png``,
    ``mEye_Alb.0.png``, ...) we can recover the true albedo by name and ignore
    Assimp's guess.  ``albedo_index`` comes from :func:`_index_albedo_files`.

    Matching is case-insensitive and tolerant of the suffixes that rips tack
    onto material names: we try an exact stem match first, then the longest
    stem that is a prefix of the material name (``mCapVis`` -> ``mCap``) or vice
    versa.  Returns a PIL image (RGBA) or ``None``.
    """
    if not mat_name or not albedo_index:
        return None
    from PIL import Image

    target = mat_name.lower()
    candidates = albedo_index.get(target)
    if not candidates:
        # Fuzzy fallback: longest stem related to the material name by prefix.
        related = [s for s in albedo_index
                   if s and (target.startswith(s) or s.startswith(target))]
        if related:
            candidates = albedo_index[max(related, key=len)]
    if not candidates:
        return None
    # Prefer files nearest the model root (the "default" outfit lives there),
    # then the plain '<mat>_Alb.png', then the lowest-numbered variant.
    candidates = sorted(
        candidates,
        key=lambda f: (f.count(os.sep), len(os.path.basename(f)), f),
    )
    try:
        return Image.open(candidates[0]).convert("RGBA")
    except Exception:
        return None


def _load_texture_override(path):
    """Load a user-supplied base-colour texture (``--texture``) as RGBA.

    Used when the model carries valid UVs but the loader can't resolve the
    referenced image -- e.g. the texture was renamed or moved out of the model's
    folder (the OSRS map's ``Runescape-Basemap.png`` ships as ``image-1.png`` in a
    sibling ``textures/`` dir, so Assimp's FBX->glTF leaves the base colour
    unresolved and every voxel comes out grey).  Big map textures exceed Pillow's
    default decompression-bomb guard, so we lift it for this explicit, trusted
    file.
    """
    from PIL import Image

    limit = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = None  # trust an explicitly-passed texture
        return Image.open(path).convert("RGBA")
    finally:
        Image.MAX_IMAGE_PIXELS = limit


def _promote_vertex_colors(geom):
    """Fold glTF ``COLOR_0`` vertex colours into a ColorVisuals before dumping.

    A glTF primitive that references a material is loaded by trimesh as a
    ``TextureVisuals`` even when it carries no texture, and its per-vertex
    ``COLOR_0`` array is stashed in ``visual.vertex_attributes['color']``.  That
    dict is **dropped by** ``Scene.dump()``, so the colours never reach the
    voxelizer and every voxel falls back to grey ("model has no colour info").

    When such a part has no usable UVs -- so its material texture could not be
    sampled anyway -- we convert it to a ``ColorVisuals`` from that COLOR_0
    array.  ``dump`` preserves vertex colours, and :func:`_extract_parts`
    already reads ``kind == "vertex"`` parts.  Parts with real UVs are left
    untouched so the texture (or ``--texture`` override) path still wins.
    """
    import trimesh

    visual = getattr(geom, "visual", None)
    if visual is None or getattr(visual, "kind", None) == "vertex":
        return
    va = getattr(visual, "vertex_attributes", None) or {}
    col = va.get("color")
    if col is None:
        return
    uv = getattr(visual, "uv", None)
    if uv is not None and len(uv) == len(geom.vertices):
        return  # has real UVs -> keep the texture path
    col = np.asarray(col)
    if col.dtype.kind == "f":       # glTF COLOR_0 is floats in 0..1
        col = np.clip(col * 255.0, 0, 255).astype(np.uint8)
    else:
        col = col.astype(np.uint8)
    geom.visual = trimesh.visual.ColorVisuals(mesh=geom, vertex_colors=col)


def _extract_parts(scene_or_mesh, model_dir, texture_override=None):
    """Flatten a Scene/Trimesh into a list of textured parts.

    Each part keeps *its own* texture and UVs -- we deliberately avoid
    ``Scene.to_geometry()``, which repacks every image into a single atlas and
    remaps UVs (that scrambles per-part colours).  For a Scene we use
    ``dump(concatenate=False)`` so each node's scene-graph transform (FBX unit
    scale, axis conversion, per-part placement) is baked into the vertices.

    ``texture_override`` is an already-loaded PIL image (see
    :func:`_load_texture_override`); when a part has usable UVs but no resolvable
    image, it is used as that part's base colour.

    Returns a list of dicts with ``vertices``, ``faces``, ``uv`` (or None),
    ``image`` (PIL, or None) and ``vcols`` (per-vertex RGBA, or None).
    """
    import trimesh

    if isinstance(scene_or_mesh, trimesh.Scene):
        # Rescue glTF COLOR_0 vertex colours before dump() discards them.
        for g in scene_or_mesh.geometry.values():
            _promote_vertex_colors(g)
        geoms = scene_or_mesh.dump(concatenate=False)
    else:
        _promote_vertex_colors(scene_or_mesh)
        geoms = [scene_or_mesh]

    # Index albedo maps once (recursively) instead of re-scanning per part.
    albedo_index = _index_albedo_files(model_dir)

    parts = []
    for g in geoms:
        if g is None or not hasattr(g, "faces") or len(g.faces) == 0:
            continue
        verts = np.asarray(g.vertices, dtype=np.float64)
        faces = np.asarray(g.faces, dtype=np.int64)

        visual = getattr(g, "visual", None)
        uv = getattr(visual, "uv", None) if visual is not None else None
        uv = np.asarray(uv, dtype=np.float64) if uv is not None else None

        # Prefer the albedo resolved by material name; fall back to whatever
        # image the loader attached (correct for OBJ/GLB, often wrong for FBX).
        mat = getattr(visual, "material", None)
        image = _albedo_for_material(getattr(mat, "name", None), albedo_index)
        if image is None and mat is not None:
            image = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
        if uv is None or len(uv) != len(verts):
            image = None  # can't sample a texture without matching UVs
        elif image is None and texture_override is not None:
            image = texture_override  # user-supplied base colour for these UVs

        vcols = None
        if image is None and getattr(visual, "kind", None) in ("vertex", "face"):
            try:
                vcols = np.asarray(visual.vertex_colors)
            except Exception:
                vcols = None

        # Alpha cutout: cutout textures (e.g. OSRS tree leaves / fountain) are
        # MASK materials whose transparent texels carry black RGB -- sampling one
        # paints a black voxel.  Record the cutoff so the colourer can drop voxels
        # that land on a "not there" texel instead.  None = ignore alpha (opaque).
        alpha_cutoff = None
        if image is not None and getattr(image, "mode", "") in ("RGBA", "LA"):
            amode = getattr(mat, "alphaMode", None)
            if amode == "MASK":
                ac = getattr(mat, "alphaCutoff", None)
                alpha_cutoff = 0.5 if ac is None else float(ac)
            elif amode == "BLEND":
                alpha_cutoff = 1.0 / 255.0  # drop only fully-transparent texels

        parts.append(dict(vertices=verts, faces=faces, uv=uv, image=image,
                          vcols=vcols, alpha_cutoff=alpha_cutoff))

    if not parts:
        raise ValueError("No triangle geometry found in model")
    return parts


def _merge_parts(parts):
    """Concatenate parts into one mesh plus aligned colour-lookup arrays.

    Returns ``(mesh, face_part, merged_uv, merged_vcols)`` where ``face_part``
    maps each merged face to its source part index, and the per-vertex ``uv`` /
    ``vcols`` arrays line up with the merged vertices.
    """
    import trimesh

    V, F, FP, UV, VC = [], [], [], [], []
    voff = 0
    for i, p in enumerate(parts):
        v, f = p["vertices"], p["faces"]
        V.append(v)
        F.append(f + voff)
        FP.append(np.full(len(f), i, dtype=np.int64))
        if p["uv"] is not None and len(p["uv"]) == len(v):
            UV.append(p["uv"])
        else:
            UV.append(np.zeros((len(v), 2), dtype=np.float64))
        if p["vcols"] is not None and len(p["vcols"]) == len(v):
            VC.append(np.asarray(p["vcols"])[:, :4])
        else:
            VC.append(np.full((len(v), 4), 255, dtype=np.uint8))
        voff += len(v)

    mesh = trimesh.Trimesh(vertices=np.vstack(V), faces=np.vstack(F), process=False)
    return mesh, np.concatenate(FP), np.vstack(UV), np.vstack(VC)


def _load_with_assimp(path: str):
    """Load a mesh through Assimp (used for FBX/3DS/etc trimesh can't read).

    Tries the ``assimp`` command-line tool first (robust, keeps textures), then
    falls back to the pyassimp Python binding (geometry only).
    """
    via_cli = _load_with_assimp_cli(path)
    if via_cli is not None:
        return via_cli

    try:
        import pyassimp
    except ImportError as e:
        raise ValueError(
            f"Reading {os.path.basename(path)} requires {_ASSIMP_HINT}."
        ) from e

    import trimesh

    with pyassimp.load(path) as scene:
        if not scene.meshes:
            raise ValueError(f"No geometry found in {path}")
        parts = []
        for m in scene.meshes:
            faces = np.asarray(m.faces)
            if faces.ndim != 2 or faces.shape[1] != 3:
                continue  # skip lines/points; we only voxelize triangles
            tm = trimesh.Trimesh(vertices=np.asarray(m.vertices),
                                 faces=faces, process=False)
            parts.append(tm)
        if not parts:
            raise ValueError(f"No triangle geometry found in {path}")
        return trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]


def _load_raw(path: str):
    """Load ``path`` into a raw trimesh Scene/Trimesh, choosing a backend by
    extension.  Returns the scene/mesh (not yet flattened into parts)."""
    import trimesh

    ext = os.path.splitext(path)[1].lower()

    # Formats trimesh can't read natively -> go straight to Assimp.
    if ext in _ASSIMP_EXTS:
        return _load_with_assimp(path)

    try:
        return trimesh.load(path, process=False)
    except Exception as e:
        # Give a clear, actionable message for known optional-dependency formats.
        if ext in _EXT_DEPS:
            raise ValueError(
                f"Reading {os.path.basename(path)} requires {_EXT_DEPS[ext]}."
            ) from e
        # Unknown/unsupported extension: try Assimp as a last resort.
        try:
            return _load_with_assimp(path)
        except Exception:
            known = ", ".join(sorted(_NATIVE_EXTS | set(_EXT_DEPS) | _ASSIMP_EXTS))
            raise ValueError(
                f"Could not load {os.path.basename(path)} (extension {ext!r}). "
                f"Supported formats: {known}. Original error: {e}"
            ) from e


def _sample_part_colors(mesh, face_part, merged_uv, merged_vcols, parts,
                        points, fallback=(160, 160, 160), progress=True,
                        batch=20000):
    """Colour each query point from the nearest surface point of its part.

    ``closest_point`` over the merged mesh gives, per query point, the nearest
    triangle; ``face_part`` tells us which part that triangle belongs to, so we
    can sample that part's *own* texture (per-texel, preserving small features
    like eyes) or its vertex colours.  Returns ``(colors, source, valid)`` where
    ``source`` is ``"texture"``, ``"vertex"`` or ``"fallback"`` and ``valid`` is a
    boolean mask (per query point) that is False where colouring failed.

    A degenerate (zero-area) nearest triangle makes ``points_to_barycentric``
    divide by zero -> NaN barycentric coords ("invalid value encountered"), which
    then cast to a black (0,0,0) colour and show up as random black squares in the
    render.  We detect those rows and flag them in ``valid`` so the caller can drop
    those voxels entirely rather than paint them black.

    A second source of black voxels is a **pure-black baked vertex colour**: some
    exporters (the OSRS Environment Exporter) assign HSL lightness 0 to opaque,
    untextured faces -- e.g. roof faces that should carry the roof colour -- which
    are finite (so the NaN check passes them) and opaque (so the cutout-alpha check
    passes them) yet sample as solid-black voxels ("random black rectangles" on the
    rooftops).  Vertex-colour samples at/below ``_BLACK_VCOL_MAX`` per channel are
    flagged in ``valid`` and dropped the same way.

    The query points are processed in batches of ``batch``.  ``closest_point``
    builds, for every point, the list of candidate triangles its bounding sphere
    might touch and concatenates them all into one array -- on a big fill that is
    tens of millions of entries and blows up memory (the model gets OOM killed).
    Batching keeps that intermediate proportional to ``batch`` instead of the
    full voxel count, so an arbitrarily large model stays bounded.
    """
    import trimesh

    n = len(points)
    out = np.empty((n, 3), dtype=np.uint8)
    out[:] = fallback
    valid = np.ones(n, dtype=bool)
    faces = mesh.faces

    starts = range(0, n, batch)
    if progress:
        try:
            from tqdm import tqdm
            starts = tqdm(list(starts), desc="Colouring", unit="batch")
        except ImportError:
            pass

    any_tex = any_vc = False
    for start in starts:
        pts = points[start:start + batch]
        # Degenerate nearest triangles divide-by-zero in closest_point and in
        # points_to_barycentric -> NaN barycentrics; ignore the warning and flag
        # those rows as invalid below (see docstring).
        with np.errstate(invalid="ignore", divide="ignore"):
            closest, _dist, tri_ids = trimesh.proximity.closest_point(mesh, pts)
            tris = mesh.triangles[tri_ids]
            bary = trimesh.triangles.points_to_barycentric(tris, closest)
        sub_valid = valid[start:start + batch]   # view -> writes land in `valid`
        bad = ~np.isfinite(bary).all(axis=1)
        if bad.any():
            sub_valid[bad] = False
        face_verts = faces[tri_ids]            # (m, 3) vertex indices
        pid = face_part[tri_ids]               # (m,) part index per point
        chunk = out[start:start + batch]       # view -> writes land in `out`

        for i, p in enumerate(parts):
            mask = pid == i
            if not mask.any():
                continue
            b = bary[mask]
            fv = face_verts[mask]
            with np.errstate(invalid="ignore"):
                if p["image"] is not None:
                    point_uv = np.einsum("ij,ijk->ik", b, merged_uv[fv])  # (k, 2)
                    col = trimesh.visual.color.uv_to_color(point_uv, p["image"])
                    chunk[mask] = col[:, :3]
                    any_tex = True
                    # Cutout texel (alpha below the material's cutoff) -> there's
                    # nothing here; drop the voxel rather than paint it black.
                    cutoff = p.get("alpha_cutoff")
                    if cutoff is not None and col.shape[1] >= 4:
                        transparent = col[:, 3] < cutoff * 255.0
                        if transparent.any():
                            sub_valid[np.nonzero(mask)[0][transparent]] = False
                elif p["vcols"] is not None:
                    fvc = merged_vcols[fv][:, :, :3].astype(float)         # (k, 3, 3)
                    point_col = np.einsum("ij,ijk->ik", b, fvc)
                    chunk[mask] = np.clip(point_col, 0, 255).astype(np.uint8)
                    any_vc = True
                    # Pure-black baked vertex colours (see _BLACK_VCOL_MAX) are
                    # an export artifact, not real geometry -- drop them rather
                    # than paint solid-black voxels on the rooftops.
                    black = point_col.max(axis=1) <= _BLACK_VCOL_MAX
                    if black.any():
                        sub_valid[np.nonzero(mask)[0][black]] = False
                # else: leave the grey fallback for this part

    source = "texture" if any_tex else ("vertex" if any_vc else "fallback")
    return out, source, valid


def voxelize(path: str, max_dim: int = 96, fill: bool = True,
             up_axis: int = 1, flip_up: bool = False, texture: str = None,
             fallback_color=(160, 160, 160), progress: bool = True) -> VoxelModel:
    """Voxelize the model at ``path``.

    max_dim : the longest dimension of the model becomes this many voxels. This
              is the user-facing size / scale control.
    fill    : if True, fill the model interior (solid); else surface shell only.
    up_axis : which model axis points up (0=X, 1=Y, 2=Z). Most OBJ/GLB are Y-up
              (the default); many CAD/STL exports are Z-up (use 2).
    flip_up : negate the up axis (use when the model is upside down, i.e. its
              "up" points toward the negative end of ``up_axis``).
    texture : path to a base-colour image to use when the model has valid UVs but
              the loader can't resolve its texture (renamed / relocated maps).
    """
    import trimesh  # noqa: F401  (import error surfaces here with a clear msg)

    tex_img = _load_texture_override(texture) if texture else None
    raw = _load_raw(path)
    parts = _extract_parts(raw, os.path.dirname(os.path.abspath(path)),
                           texture_override=tex_img)
    mesh, face_part, merged_uv, merged_vcols = _merge_parts(parts)

    extents = mesh.extents
    longest = float(max(extents))
    if longest <= 0:
        raise ValueError("Model has zero size")
    pitch = longest / max_dim

    if progress:
        print(f"Voxelizing (pitch={pitch:.4g}, target longest side={max_dim} voxels) ...")
    vox = mesh.voxelized(pitch=pitch)
    if fill:
        try:
            vox = vox.fill()
        except Exception:
            # Fill can fail on non-watertight meshes; fall back to the shell.
            if progress:
                print("  interior fill failed (non-watertight mesh); using shell")

    indices = np.asarray(vox.sparse_indices, dtype=np.int64)   # (N, 3) grid idx
    points = np.asarray(vox.points, dtype=np.float64)          # (N, 3) world centres
    if len(indices) == 0:
        raise ValueError("Voxelization produced no voxels; try a larger --size")

    if progress:
        print(f"  {len(indices)} voxels; sampling colours ...")
    colors, source, valid = _sample_part_colors(
        mesh, face_part, merged_uv, merged_vcols, parts, points,
        fallback=fallback_color, progress=progress)
    if not valid.all():
        dropped = int((~valid).sum())
        if progress:
            print(f"  dropping {dropped} voxel(s) with no valid colour "
                  f"(transparent/cutout texel or degenerate triangle)")
        indices = indices[valid]
        colors = colors[valid]
    if source == "fallback":
        rgb = tuple(int(c) for c in fallback_color)
        warnings.warn(
            f"No texture or vertex colours found in '{os.path.basename(path)}'; "
            f"using default grey {rgb} for every voxel.",
            stacklevel=2,
        )
        if progress:
            print(f"  WARNING: model has no colour data -- using default grey {rgb}")

    # --- re-axis to Minecraft (x east, y up, z south) -------------------
    # Map the chosen up axis to MC-y; keep the other two as x and z.
    horiz = [a for a in (0, 1, 2) if a != up_axis]
    mc = np.empty_like(indices)
    mc[:, 0] = indices[:, horiz[0]]
    mc[:, 1] = indices[:, up_axis]
    mc[:, 2] = indices[:, horiz[1]]
    if flip_up:  # model's "up" points the other way -> flip vertically
        mc[:, 1] = mc[:, 1].max() - mc[:, 1]

    return VoxelModel(mc, colors)


def _chunk_face_bins(mc_x_idx, mc_z_idx, faces, chunk):
    """Group faces into x-z chunks by their footprint -> ``{(cx, cz): face_ids}``.

    ``mc_x_idx`` / ``mc_z_idx`` are the per-vertex Minecraft x / z grid indices
    (float).  A face is assigned to **every** chunk its bounding box overlaps, so a
    triangle straddling a boundary is voxelized on both sides (the per-chunk crop
    later dedups the shared voxels) -- that's what keeps the chunk shells seamless.
    The common single-chunk case is grouped vectorised; only boundary-spanning
    faces fall to a short Python expansion.
    """
    fx = mc_x_idx[faces]            # (m, 3)
    fz = mc_z_idx[faces]
    cx0 = np.floor(fx.min(axis=1) / chunk).astype(np.int64)
    cx1 = np.floor(fx.max(axis=1) / chunk).astype(np.int64)
    cz0 = np.floor(fz.min(axis=1) / chunk).astype(np.int64)
    cz1 = np.floor(fz.max(axis=1) / chunk).astype(np.int64)

    bins: dict[tuple[int, int], list] = {}
    single = (cx0 == cx1) & (cz0 == cz1)
    # Vectorised grouping of single-chunk faces via a sort on a packed key.
    s_ids = np.nonzero(single)[0]
    if len(s_ids):
        czs = cz0[s_ids]
        cxs = cx0[s_ids]
        base_z = int(czs.min())
        span = int(czs.max() - base_z) + 1
        key = cxs * span + (czs - base_z)
        order = np.argsort(key, kind="stable")
        ids_sorted = s_ids[order]
        cuts = np.nonzero(np.diff(key[order]))[0] + 1
        for grp in np.split(ids_sorted, cuts):
            bins[(int(cx0[grp[0]]), int(cz0[grp[0]]))] = grp
    # Boundary-spanning faces (rare for fine meshes): expand to each chunk.
    extra: dict[tuple[int, int], list] = {}
    for fi in np.nonzero(~single)[0]:
        for cx in range(int(cx0[fi]), int(cx1[fi]) + 1):
            for cz in range(int(cz0[fi]), int(cz1[fi]) + 1):
                extra.setdefault((cx, cz), []).append(int(fi))
    for k, ids in extra.items():
        arr = np.asarray(ids, dtype=np.int64)
        bins[k] = np.concatenate([bins[k], arr]) if k in bins else arr
    return bins


# Shared read-only voxelization state for parallel workers.  Populated in the
# parent *before* the fork pool starts so workers inherit the big mesh arrays via
# copy-on-write instead of pickling them per task (see _voxelize_chunks_parallel).
_VOX_CTX: dict = {}


def _voxelize_one_chunk(cx, cz, face_ids, ctx):
    """Voxelize + colour a single x-z chunk; return ``(mc, cols)`` or ``None``.

    The extracted body of the per-chunk loop, shared by the serial and parallel
    paths so they stay byte-identical.  Builds a submesh from this chunk's faces,
    voxelizes it, drops voxels that belong to a neighbour chunk (boundary dedup),
    and colours against the local submesh.  ``ctx`` carries the shared mesh arrays
    and grid parameters.
    """
    import trimesh

    verts, faces_all = ctx["verts"], ctx["faces_all"]
    pitch, origin, inv, chunk = ctx["pitch"], ctx["origin"], ctx["inv"], ctx["chunk"]
    horiz, up_axis = ctx["horiz"], ctx["up_axis"]
    n_x, n_y, n_z = ctx["n_x"], ctx["n_y"], ctx["n_z"]

    sub_fv = faces_all[face_ids]                  # (k, 3) global vertex idx
    uniq, invf = np.unique(sub_fv, return_inverse=True)
    submesh = trimesh.Trimesh(vertices=verts[uniq],
                              faces=invf.reshape(-1, 3), process=False)
    try:
        vox = submesh.voxelized(pitch=pitch)
    except Exception:
        return None
    pts = np.asarray(vox.points, dtype=np.float64)
    if len(pts) == 0:
        return None
    gi = np.round((pts - origin) * inv).astype(np.int64)   # model-axis indices
    gx = gi[:, horiz[0]]
    gz = gi[:, horiz[1]]
    # Keep only voxels that actually belong to this chunk (dedup boundaries).
    keep = (np.floor_divide(gx, chunk) == cx) & (np.floor_divide(gz, chunk) == cz)
    if not keep.any():
        return None
    gi, pts = gi[keep], pts[keep]

    # Colour against the chunk's *submesh*, not the whole model (see the chunked
    # design note): face_part/UV/vcols are sliced to the submesh; ``parts`` shared.
    cols, _src, valid = _sample_part_colors(
        submesh, ctx["face_part"][face_ids], ctx["merged_uv"][uniq],
        ctx["merged_vcols"][uniq], ctx["parts"], pts,
        fallback=ctx["fallback_color"], progress=False)
    # Drop voxels whose nearest triangle was degenerate (NaN colour -> black).
    if not valid.all():
        gi, cols = gi[valid], cols[valid]
        if len(gi) == 0:
            return None

    mc = np.empty_like(gi)
    mc[:, 0] = np.clip(gi[:, horiz[0]], 0, n_x)
    mc[:, 1] = np.clip(gi[:, up_axis], 0, n_y)
    mc[:, 2] = np.clip(gi[:, horiz[1]], 0, n_z)
    if ctx["flip_up"]:
        mc[:, 1] = n_y - mc[:, 1]
    return mc, cols


def _fork_ok():
    """True if the 'fork' start method is available (the COW sharing needs it)."""
    import multiprocessing as mp
    return "fork" in mp.get_all_start_methods()


def _vox_worker_task(args):
    """Worker entry: voxelize one chunk and write its ``.npz`` straight to disk.

    Reads the shared mesh state from the inherited ``_VOX_CTX`` global (so nothing
    big crosses the process boundary) and writes the chunk file itself -- which also
    parallelises the many-small-file output that dominates on slow mounts.  Returns
    ``(cx, cz, voxel_count)`` so the parent can update the store's key set.  The
    file format matches :meth:`ChunkStore.write_chunk` exactly.
    """
    cx, cz, face_ids = args
    ctx = _VOX_CTX
    res = _voxelize_one_chunk(cx, cz, face_ids, ctx)
    if res is None:
        return (cx, cz, 0)
    mc, cols = res
    path = os.path.join(ctx["store_root"], f"{cx}_{cz}.npz")
    np.savez(path, coords=np.ascontiguousarray(mc, dtype=np.int32),
             colors=np.ascontiguousarray(cols, dtype=np.uint8))
    return (cx, cz, len(mc))


def _limit_worker_threads():
    """Pool initializer: cap native thread pools to one thread per worker.

    Each worker already processes one chunk at a time, so letting BLAS/OpenMP fan
    out *inside* every worker only oversubscribes the CPU and piles on memory --
    a contributor to the out-of-memory worker kills the parallel path guards
    against.  Best-effort across backends.
    """
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, "1")
    try:
        import threadpoolctl
        threadpoolctl.threadpool_limits(1)
    except Exception:
        pass


def _voxelize_chunks_serial(items, ctx, store, progress, desc="Chunks"):
    """Voxelize the given ``[((cx, cz), face_ids), ...]`` in-process; return voxels."""
    seq = items
    if progress:
        try:
            from tqdm import tqdm
            seq = tqdm(items, desc=desc, unit="chunk")
        except ImportError:
            pass
    total = 0
    for (cx, cz), face_ids in seq:
        res = _voxelize_one_chunk(cx, cz, face_ids, ctx)
        if res is None:
            continue
        mc, cols = res
        store.write_chunk(int(cx), int(cz), mc, cols)
        total += len(mc)
    return total


def _voxelize_chunks_parallel(items, ctx, store, jobs, progress):
    """Voxelize chunks across a fork pool, degrading gracefully on worker death.

    Big mesh arrays are shared copy-on-write (``ctx`` is published to ``_VOX_CTX``
    before the fork pool spawns); each task ships only ``(cx, cz, face_ids)`` and
    writes its own ``.npz``.  If a worker is terminated abruptly -- typically the OS
    OOM killer when too many large chunks voxelize at once, or a native fork-safety
    crash -- the pool breaks.  We then keep every chunk that already finished (its
    file is on disk), and retry only the *unfinished* chunks with **half** the
    workers, finally falling back to in-process serial.  So the run always completes
    at the most parallelism the machine can actually sustain.  Returns total voxels.
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool

    global _VOX_CTX
    _VOX_CTX = ctx

    tasks = {(int(cx), int(cz)): fid for (cx, cz), fid in items}
    done: set = set()
    total = 0
    broke = False
    try:
        with ProcessPoolExecutor(max_workers=jobs,
                                 mp_context=mp.get_context("fork"),
                                 initializer=_limit_worker_threads) as ex:
            futmap = {ex.submit(_vox_worker_task, (cx, cz, fid)): (cx, cz)
                      for (cx, cz), fid in tasks.items()}
            it = as_completed(futmap)
            if progress:
                try:
                    from tqdm import tqdm
                    it = tqdm(it, total=len(futmap), desc="Chunks", unit="chunk")
                except ImportError:
                    pass
            try:
                for fut in it:
                    cx, cz, count = fut.result()
                    done.add((cx, cz))
                    if count:
                        store._keys.add((cx, cz))
                        total += count
            except BrokenProcessPool:
                broke = True
    finally:
        _VOX_CTX = {}

    if not broke:
        return total

    # A worker died: finish only what's left, at lower parallelism.
    remaining = [(k, fid) for k, fid in tasks.items() if k not in done]
    next_jobs = jobs // 2
    if next_jobs > 1:
        warnings.warn(
            f"A voxelize worker died (likely out of memory with {jobs} workers); "
            f"retrying the remaining {len(remaining)} of {len(tasks)} chunks with "
            f"{next_jobs} workers. Pass -j {next_jobs} (or a smaller --chunk) to "
            f"avoid this next time.", stacklevel=2)
        if progress:
            print(f"  worker died; retrying {len(remaining)} chunks with "
                  f"{next_jobs} workers ...")
        total += _voxelize_chunks_parallel(remaining, ctx, store, next_jobs, progress)
    else:
        warnings.warn(
            f"A voxelize worker died (likely out of memory); finishing the "
            f"remaining {len(remaining)} of {len(tasks)} chunks serially. Use a "
            f"smaller --chunk to keep this parallel within memory.", stacklevel=2)
        if progress:
            print(f"  worker died; finishing {len(remaining)} chunks serially ...")
        total += _voxelize_chunks_serial(remaining, ctx, store, progress,
                                         desc="Chunks (serial)")
    return total


def voxelize_chunked(path: str, store, max_dim: int = 96, chunk: int = 256,
                     up_axis: int = 1, flip_up: bool = False, texture: str = None,
                     fallback_color=(160, 160, 160), progress: bool = True,
                     jobs: int = 1):
    """Voxelize ``path`` into a :class:`~voxelmc.voxelstore.ChunkStore` in chunks.

    Memory-bounded counterpart of :func:`voxelize` for arbitrarily large models:
    the mesh is loaded once, faces are binned into ``chunk``-voxel x-z columns, and
    each chunk is voxelized from a *submesh* (so the dense voxel grid only ever
    spans one chunk, not the whole model -- this is what avoids the whole-mesh
    voxelizer OOM).  Colours are sampled with the already-batched
    :func:`_sample_part_colors`.  Produces the **surface shell** (no interior fill;
    a per-chunk fill isn't watertight), which is visually identical from outside.

    ``jobs`` > 1 voxelizes/colours chunks across that many fork-based worker
    processes (the per-chunk submesh + colour query is independent).

    Fills ``store`` and returns it (with ``bounds``/``pitch`` set + meta saved).
    """
    tex_img = _load_texture_override(texture) if texture else None
    raw = _load_raw(path)
    parts = _extract_parts(raw, os.path.dirname(os.path.abspath(path)),
                           texture_override=tex_img)
    mesh, face_part, merged_uv, merged_vcols = _merge_parts(parts)

    extents = mesh.extents
    longest = float(max(extents))
    if longest <= 0:
        raise ValueError("Model has zero size")
    pitch = longest / max_dim
    origin = mesh.bounds[0].astype(np.float64)

    horiz = [a for a in (0, 1, 2) if a != up_axis]
    # Global Minecraft-axis voxel extents (indices run 0 .. N inclusive-ish).
    n_model = np.round(extents / pitch).astype(np.int64)
    n_x, n_y, n_z = int(n_model[horiz[0]]), int(n_model[up_axis]), int(n_model[horiz[1]])
    store.pitch = pitch
    store.chunk = chunk
    store.bounds = np.array([[0, 0, 0], [n_x, n_y, n_z]], dtype=np.int64)

    # Per-vertex MC x / z grid indices, used only to bin faces into chunks.
    inv = 1.0 / pitch
    mc_x_idx = (mesh.vertices[:, horiz[0]] - origin[horiz[0]]) * inv
    mc_z_idx = (mesh.vertices[:, horiz[1]] - origin[horiz[1]]) * inv
    bins = _chunk_face_bins(mc_x_idx, mc_z_idx, mesh.faces, chunk)

    items = list(bins.items())
    # Shared, read-only across all chunks; handed to workers via fork (see
    # _voxelize_chunks_parallel) so the big mesh arrays aren't pickled per task.
    ctx = dict(
        verts=mesh.vertices, faces_all=mesh.faces, face_part=face_part,
        merged_uv=merged_uv, merged_vcols=merged_vcols, parts=parts,
        origin=origin, pitch=pitch, inv=inv, chunk=chunk, horiz=horiz,
        up_axis=up_axis, n_x=n_x, n_y=n_y, n_z=n_z, flip_up=flip_up,
        fallback_color=fallback_color, store_root=store.root,
    )

    use_parallel = bool(jobs and jobs > 1 and len(items) > 1 and _fork_ok())
    if progress:
        how = (f"{min(jobs, len(items))} workers" if use_parallel else "serial")
        print(f"Voxelizing in {len(bins)} chunks, {how} "
              f"(pitch={pitch:.4g}, longest side={max_dim} voxels, chunk={chunk}) ...")
        if jobs and jobs > 1 and not use_parallel and len(items) > 1:
            print("  (parallel voxelize needs the 'fork' start method; running serial)")

    if use_parallel:
        total = _voxelize_chunks_parallel(items, ctx, store,
                                          min(jobs, len(items)), progress)
    else:
        total = _voxelize_chunks_serial(items, ctx, store, progress)

    store.save_meta()
    if progress:
        print(f"  wrote {total} voxels across {len(store.keys())} chunks")
    return store

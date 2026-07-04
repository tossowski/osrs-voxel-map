"""Command line entry point for voxelmc.

    python -m voxelmc MODEL [options]
    python voxelize_model.py MODEL [options]

``MODEL`` is a textured 3D model (``.obj``/``.glb``/``.gltf``/``.ply``/``.stl``/
``.off``/``.3mf``/``.dae``/``.fbx`` ...) or a legacy ``x,y,z,r,g,b`` voxel ``.txt``
file.  By default it produces an interactive isometric web map; pass ``--world``
to also write a Minecraft world.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

# Past this longest-side voxel count the in-memory pipeline (full voxel array +
# occupancy set) gets heavy, so we switch to the chunked, streaming pipeline.
CHUNK_THRESHOLD = 1500


def _parse_color(text):
    """Parse 'transparent', '#rrggbb', or 'r,g,b' into an RGBA tuple."""
    text = text.strip().lower()
    if text in ("transparent", "none", "clear"):
        return (0, 0, 0, 0)
    if text.startswith("#"):
        h = text[1:]
        if len(h) == 6:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255)
    if "," in text:
        parts = [int(p) for p in text.split(",")]
        if len(parts) == 3:
            return (*parts, 255)
        if len(parts) == 4:
            return tuple(parts)
    raise argparse.ArgumentTypeError(f"bad colour: {text!r}")


def build_parser():
    p = argparse.ArgumentParser(
        prog="voxelmc",
        description="Turn a textured 3D model into a Minecraft-style interactive "
                    "isometric map (and optionally a Cubic Chunks world).")
    p.add_argument("model",
                   help="3D model file (.obj/.glb/.gltf/.ply/.stl/.off/.3mf/.dae/.fbx/..."
                        "), or a legacy x,y,z,r,g,b .txt voxel file")
    p.add_argument("-o", "--output", default="./output",
                   help="output directory for the interactive map (default: ./output)")
    p.add_argument("--title", default=None, help="title shown in the web map")

    g = p.add_argument_group("voxelization (ignored for .txt input)")
    g.add_argument("-s", "--size", "--max-dim", dest="size", type=int, default=96,
                   help="longest model dimension in voxels -- the size/scale knob (default: 96)")
    g.add_argument("--no-fill", action="store_true", help="surface shell only, don't fill interior")
    g.add_argument("--up-axis", choices=["x", "y", "z", "-x", "-y", "-z"], default="y",
                   help="which model axis points up (default: y; use z for many "
                        "CAD/STL exports). Prefix with '-' if the model comes out "
                        "upside down, e.g. '-z'")
    g.add_argument("--texture", metavar="PATH", default=None,
                   help="base-colour image to use when the model has UVs but its "
                        "texture can't be resolved (renamed/relocated maps, e.g. a "
                        "map shipped as image-1.png)")
    g.add_argument("--chunk", type=int, default=256, metavar="N",
                   help="chunk edge in voxels for the memory-bounded pipeline used "
                        f"automatically past --size {CHUNK_THRESHOLD}; 0 forces the "
                        "in-memory pipeline (default: 256)")
    g.add_argument("--keep-chunks", action="store_true",
                   help="keep the temporary voxel chunk store instead of deleting it")

    r = p.add_argument_group("rendering")
    r.add_argument("--block-size", type=int, default=12,
                   help="pixel width of each cube in the render (default: 12)")
    r.add_argument("--ao", action="store_true",
                   help="smooth lighting: ambient-occlusion shading that darkens "
                        "voxel creases/edges (slower; pairs well with --antialias)")
    r.add_argument("--antialias", "--aa", dest="antialias", type=int, default=1,
                   metavar="K",
                   help="supersample each tile Kx then downsample, for smoother "
                        "cube edges when zoomed in (2 or 3 is plenty; default: 1 = off)")
    r.add_argument("--directions", type=int, choices=[1, 2, 4], default=4,
                   help="number of cardinal viewpoints in the web map (90-degree "
                        "rotations you can switch between); 1, 2 or 4 (default: 4)")
    r.add_argument("--background", type=_parse_color, default=(0, 0, 0, 0),
                   help="map background: 'transparent', '#rrggbb', or 'r,g,b' (default: transparent)")
    r.add_argument("--png", metavar="PATH", default=None,
                   help="also save the flat full-resolution render to this PNG")
    r.add_argument("--no-map", action="store_true",
                   help="skip the interactive web map (use with --png or --world)")
    r.add_argument("-j", "--jobs", type=int, default=None, metavar="N",
                   help="worker processes for tile rendering/downsampling "
                        "(default: all CPU cores; 1 = serial)")

    w = p.add_argument_group("minecraft world (optional)")
    w.add_argument("--world", metavar="DIR", default=None,
                   help="also write a Cubic Chunks Minecraft world to this directory")
    w.add_argument("--world-block-id", type=int, default=1,
                   help="block id placed for every voxel in the world (default: 1 = stone)")
    w.add_argument("--start", nargs=3, type=int, metavar=("X", "Y", "Z"), default=(0, 4, 0),
                   help="block offset of the model origin in the world (default: 0 4 0)")

    p.add_argument("-q", "--quiet", action="store_true", help="suppress progress output")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    progress = not args.quiet
    args.jobs = (os.cpu_count() or 1) if args.jobs is None else max(1, args.jobs)

    from .voxelmodel import VoxelModel

    title = args.title or os.path.splitext(os.path.basename(args.model))[0]
    ext = os.path.splitext(args.model)[1].lower()

    # --- chunked, streaming pipeline (large models, bounded memory) -----
    if ext != ".txt" and args.chunk and args.size > CHUNK_THRESHOLD:
        return _run_chunked(args, title, progress)

    # --- get a VoxelModel (in-memory pipeline) -------------------------
    if ext == ".txt":
        if progress:
            print(f"Loading voxel text file {args.model} ...")
        model = VoxelModel.from_text(args.model)
    else:
        from . import voxelizer
        flip_up = args.up_axis.startswith("-")
        model = voxelizer.voxelize(
            args.model, max_dim=args.size, fill=not args.no_fill,
            up_axis="xyz".index(args.up_axis[-1]), flip_up=flip_up,
            texture=args.texture, progress=progress)

    if len(model) == 0:
        print("No voxels produced; nothing to do.", file=sys.stderr)
        return 1
    if progress:
        print(f"Model: {len(model)} voxels, bounding box {model.shape} (x, y, z)")

    # --- flat PNG (default view only) ----------------------------------
    if args.png:
        from . import isometric
        image = isometric.render(model, block_size=args.block_size,
                                 background=args.background, progress=progress,
                                 ao=args.ao, antialias=args.antialias)
        os.makedirs(os.path.dirname(os.path.abspath(args.png)), exist_ok=True)
        image.save(args.png)
        if progress:
            print(f"Saved render to {args.png}")

    # --- interactive web map -------------------------------------------
    if not args.no_map:
        from . import webmap

        directions = [(sub, label, model.rotated(k))
                      for sub, label, k in _direction_turns(args.directions)]

        index = webmap.build(directions, args.output, title=title,
                             background=args.background,
                             block_size=args.block_size, progress=progress,
                             jobs=args.jobs, ao=args.ao, antialias=args.antialias)
        if progress:
            print(f"\nInteractive map written to {args.output}")
            print(f"  open it with:  cd {args.output} && python -m http.server")
            print(f"  then browse:   http://localhost:8000/")
            print(f"  (index: {index})")

    # --- minecraft world -----------------------------------------------
    if args.world:
        from . import world_writer
        world_writer.write_world(model, args.world, start=tuple(args.start),
                                 block_id=args.world_block_id, progress=progress)

    return 0


def _direction_turns(n_directions):
    """``(subdir, label, quarter_turns)`` per cardinal viewpoint.

    Labels name the corner the camera looks from (x east, z south); the web map
    lets you rotate between them.
    """
    turns = {1: [0], 2: [0, 2], 4: [0, 1, 2, 3]}[n_directions]
    labels = {0: "SE", 1: "SW", 2: "NW", 3: "NE"}
    return [(f"r{k}", labels[k], k) for k in turns]


def _run_chunked(args, title, progress):
    """Large-model path: voxelize to an on-disk chunk store, stream the web map.

    Bounded memory regardless of size; produces the interactive map only (the flat
    --png and the solid --world both need the whole model in memory, so they're
    not supported here -- see the chunked-pipeline notes in CLAUDE.md)."""
    from . import voxelizer, webmap
    from .voxelstore import ChunkStore

    if args.no_fill and progress:
        print("note: --no-fill is implied by the chunked pipeline (surface shell).")
    for flag, name in ((args.png, "--png"), (args.world, "--world")):
        if flag:
            print(f"warning: {name} is not supported with the chunked pipeline "
                  f"(needs the whole model in memory); skipping it.", file=sys.stderr)

    os.makedirs(args.output, exist_ok=True)
    work = os.path.join(args.output, ".voxel_chunks")
    flip_up = args.up_axis.startswith("-")
    store = ChunkStore(work, chunk=args.chunk)
    try:
        voxelizer.voxelize_chunked(
            args.model, store, max_dim=args.size, chunk=args.chunk,
            up_axis="xyz".index(args.up_axis[-1]), flip_up=flip_up,
            texture=args.texture, progress=progress, jobs=args.jobs)

        if not store.keys():
            print("No voxels produced; nothing to do.", file=sys.stderr)
            return 1

        if args.no_map:
            print("Nothing to write (--no-map with no supported chunked outputs).",
                  file=sys.stderr)
            return 0

        index = webmap.build_streaming(
            store, _direction_turns(args.directions), args.output, title=title,
            background=args.background, block_size=args.block_size,
            progress=progress, jobs=args.jobs, ao=args.ao, antialias=args.antialias)
        if progress:
            print(f"\nInteractive map written to {args.output}")
            print(f"  open it with:  cd {args.output} && python -m http.server")
            print(f"  then browse:   http://localhost:8000/")
            print(f"  (index: {index})")
    finally:
        if not args.keep_chunks and os.path.isdir(work):
            shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

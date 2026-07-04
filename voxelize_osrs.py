#!/usr/bin/env python3
"""Stitch many OSRS regions into one interactive isometric web map.

Pipeline, one region at a time (bounded memory):

  1. (optional) export each region's ``scene.gltf`` headlessly with the OSRS
     Environment Exporter CLI -- ``--export --flat --cache-dir ... <id> 1``
     (radius **1** = exactly that one region; radius 0 exports nothing).
  2. voxelize each region at a shared fixed pitch into a persistent ChunkStore,
     placed at its global offset (see voxelmc/regionmap.py).
  3. render the web map from the store.

``--render-every N`` re-renders the map every N regions so you can open
``output/index.html`` (via ``python -m http.server`` in the output dir) and watch
progress live -- viewing is read-only and never interrupts the build.

**Auto-resume.** A whole-map build is far too big to finish in one sitting, so the
build is resumable: re-run the *same command with the same ``-o``* and it picks up
where it left off.  Exports are skipped when the region's ``scene.gltf`` is already
on disk; voxelization is skipped for regions recorded in
``<output>/.voxel_chunks/voxelized_regions.json`` (written after each region merges
into the store).  Merging is idempotent (de-duped by voxel coordinate), so a region
interrupted mid-merge is simply redone correctly on the next run.  ``--restart``
throws away prior voxelization (the chunk store + manifest) and rebuilds from
scratch; exported gltfs are kept (they're the expensive Java step and safe to reuse).

Examples
--------
    # regions already exported under <root>/reg_<id>/scene.gltf
    python voxelize_osrs.py --regions 12850 13106 \
        --export-root "/path/to/exporter/output" -o output_osrs

    # export them first, then build (Windows exporter via cmd.exe / java)
    python voxelize_osrs.py --regions 12850 13106 \
        --export-root "/path/to/exporter/output" \
        --exporter-dir "/path/to/exporter" \
        --cache-dir "caches\\2026-06-30-rev239-2" -o output_osrs

    # a whole rectangle of regions given by two opposite corners
    python voxelize_osrs.py --region-rect 12850 13108 \
        --export-root "/path/to/exporter/output" -o output_osrs
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile


def _run_via_bat(lines: list[str]) -> subprocess.CompletedProcess:
    """Run cmd.exe commands through a temp ``.bat`` file, from WSL.

    ``subprocess.run(["cmd.exe", "/c", "<cmd with quotes>"])`` does NOT work for
    any *quoted* argument: the WSL->Windows interop layer mangles the embedded
    double quotes when it reconstructs the command line, so cmd fails with "The
    filename, directory name, or volume label syntax is incorrect." -- fatal here
    because the exporter path contains a space (``OneDrive - UW-Madison``) and so
    must be quoted.  Writing the commands to a ``.bat`` and executing that file
    lets cmd read the quotes off disk instead.  The ``.bat`` is placed in Windows
    ``%TEMP%`` (a space-free path) so its own path needs no quoting either.
    """
    temp_win = subprocess.run(["cmd.exe", "/c", "echo %TEMP%"],
                              capture_output=True, text=True).stdout.strip()
    temp_wsl = subprocess.run(["wslpath", "-u", temp_win],
                              capture_output=True, text=True).stdout.strip()
    fd, bat_wsl = tempfile.mkstemp(suffix=".bat", dir=temp_wsl)
    os.close(fd)
    try:
        with open(bat_wsl, "w", newline="\r\n") as f:
            f.write("@echo off\r\n" + "\r\n".join(lines) + "\r\n")
        bat_win = subprocess.run(["wslpath", "-w", bat_wsl],
                                 capture_output=True, text=True).stdout.strip()
        return subprocess.run(["cmd.exe", "/c", bat_win],
                              capture_output=True, text=True)
    finally:
        os.remove(bat_wsl)


def export_region(exporter_dir: str, cache_dir: str, export_root: str,
                  region_id: int, scale: str = "1:128") -> bool:
    """Headlessly export one region's gltf via the exporter CLI (radius 1).

    Writes into ``<export_root>/reg_<id>`` (an *absolute* ``--export-dir``), which
    is exactly where the rest of the pipeline reads it -- so ``--export-root`` is
    the single source of truth and need not sit under ``--exporter-dir``.
    """
    reg_dir = os.path.join(export_root, f"reg_{region_id}")
    os.makedirs(reg_dir, exist_ok=True)
    # The exporter is a Windows jar; drive it through cmd.exe under WSL (via a
    # temp .bat -- see _run_via_bat for why an inline cmd.exe /c fails).  Both the
    # exporter dir (cwd, for the cache) and the output dir are passed as absolute
    # Windows paths.
    win_dir = subprocess.run(["wslpath", "-w", exporter_dir],
                             capture_output=True, text=True).stdout.strip()
    win_out = subprocess.run(["wslpath", "-w", reg_dir],
                             capture_output=True, text=True).stdout.strip()
    r = _run_via_bat([
        f'cd /d "{win_dir}"',
        (f'java -jar osrs-environment-exporter-2.7.0.jar --export --flat '
         f'--cache-dir "{cache_dir}" --scale {scale} '
         f'--export-dir "{win_out}" {region_id} 1'),
    ])
    gltf = os.path.join(reg_dir, "scene.gltf")
    ok = os.path.exists(gltf) and os.path.getsize(gltf) > 1024
    if not ok:
        sys.stderr.write(f"  export of region {region_id} produced no geometry\n")
        sys.stderr.write(r.stdout[-400:] + r.stderr[-400:] + "\n")
    return ok


def expand_region_rect(corner_a: int, corner_b: int) -> list[int]:
    """Every region id in the rectangle spanned by two corner region ids.

    A region id packs its grid coordinate as ``(region_x << 8) | region_y``
    (see voxelmc/regionmap.py), so the two corners give an inclusive range of
    ``region_x`` and of ``region_y``; return every id in that grid, row-major.
    """
    ax, ay = corner_a >> 8, corner_a & 0xFF
    bx, by = corner_b >> 8, corner_b & 0xFF
    x0, x1 = sorted((ax, bx))
    y0, y1 = sorted((ay, by))
    return [(rx << 8) | ry
            for rx in range(x0, x1 + 1)
            for ry in range(y0, y1 + 1)]


def _progress_path(store_dir: str) -> str:
    """Path of the resume manifest (which regions are already in the store)."""
    return os.path.join(store_dir, "voxelized_regions.json")


def load_progress(store_dir: str) -> set[int]:
    """Region ids already voxelized into ``store_dir`` (empty set if none)."""
    try:
        with open(_progress_path(store_dir)) as f:
            return set(json.load(f).get("voxelized", []))
    except (OSError, ValueError):
        return set()


def save_progress(store_dir: str, done: set[int]) -> None:
    """Persist the resume manifest atomically (survives a mid-write kill)."""
    os.makedirs(store_dir, exist_ok=True)
    path = _progress_path(store_dir)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"voxelized": sorted(done)}, f)
    os.replace(tmp, path)   # atomic on POSIX -> manifest is never half-written


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--regions", type=int, nargs="+",
                   help="explicit region ids to include (e.g. 12850 13106)")
    g.add_argument("--region-rect", type=int, nargs=2, metavar=("CORNER_A", "CORNER_B"),
                   help="two opposite corner region ids; every region in the "
                        "rectangle they span is included (e.g. 12850 13106)")
    p.add_argument("--export-root", required=True,
                   help="dir holding/receiving reg_<id>/scene.gltf per region")
    p.add_argument("-o", "--output", default="output_osrs",
                   help="output dir for the interactive map (default: output_osrs)")
    p.add_argument("--region-voxels", type=int, default=500,
                   help="voxels across one 64-tile region -- the resolution/'500 "
                        "max size' knob (default: 500)")
    p.add_argument("--chunk", type=int, default=256, help="store chunk edge (voxels)")
    p.add_argument("--directions", type=int, choices=[1, 2, 4], default=4)
    p.add_argument("--block-size", type=int, default=12)
    p.add_argument("--ao", action="store_true",
                   help="smooth lighting: ambient-occlusion shading that darkens "
                        "voxel creases/edges (slower; pairs well with --antialias)")
    p.add_argument("--antialias", "--aa", dest="antialias", type=int, default=1,
                   metavar="K",
                   help="supersample each tile Kx then downsample for smoother "
                        "edges when zoomed in (2 or 3 is plenty; default: 1 = off)")
    p.add_argument("-j", "--jobs", type=int, default=None)
    p.add_argument("--render-every", type=int, default=0, metavar="N",
                   help="re-render the map every N regions for live viewing "
                        "(0 = only once at the end)")
    p.add_argument("--exporter-dir", default=None,
                   help="if set, export each region's gltf with this exporter "
                        "install before voxelizing")
    p.add_argument("--cache-dir", default=None,
                   help="exporter cache dir (relative to --exporter-dir), required "
                        "with --exporter-dir")
    p.add_argument("--title", default="OSRS Map")
    p.add_argument("--restart", action="store_true",
                   help="discard prior voxelization (the chunk store + resume "
                        "manifest) and rebuild from scratch; exported gltfs are "
                        "kept.  Without it, re-running the same command resumes.")
    args = p.parse_args(argv)
    args.jobs = (os.cpu_count() or 1) if args.jobs is None else max(1, args.jobs)

    if args.region_rect:
        args.regions = expand_region_rect(*args.region_rect)
        print(f"Rectangle {args.region_rect[0]}..{args.region_rect[1]} -> "
              f"{len(args.regions)} region(s)")

    from voxelmc import regionmap, webmap
    from voxelmc.cli import _direction_turns

    os.makedirs(args.output, exist_ok=True)
    store_dir = os.path.join(args.output, ".voxel_chunks")

    if args.restart and os.path.isdir(store_dir):
        print(f"--restart: clearing prior voxelization at {store_dir}")
        shutil.rmtree(store_dir)

    # Guard against silently mixing resolutions on resume: build_store re-opens an
    # existing store and keeps its *original* pitch, so a changed --region-voxels
    # would voxelize new regions onto a grid that doesn't tessellate with the old
    # ones.  Fail loudly instead -- the user wants a fresh -o or --restart.
    requested_pitch = regionmap.REGION_TILES / float(args.region_voxels)
    meta_path = os.path.join(store_dir, "meta.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                stored_pitch = json.load(f).get("pitch")
        except (OSError, ValueError):
            stored_pitch = None
        if stored_pitch and abs(stored_pitch - requested_pitch) > 1e-9:
            prev_voxels = round(regionmap.REGION_TILES / stored_pitch)
            p.error(
                f"existing store in {store_dir} was built at --region-voxels "
                f"{prev_voxels} (pitch {stored_pitch:.6g}), but this run asks for "
                f"--region-voxels {args.region_voxels} (pitch {requested_pitch:.6g}). "
                f"Resuming would mix resolutions -- use --restart or a fresh -o.")

    def render():
        # Nothing voxelized yet (e.g. every export produced no geometry) means
        # there is no store on disk -- skip rather than crash on a missing
        # meta.json.
        if not os.path.exists(os.path.join(store_dir, "meta.json")):
            print("  (no voxels in store yet -- nothing to render)")
            return
        store = regionmap.ChunkStore.open(store_dir)
        if not store.keys():
            return
        webmap.build_streaming(
            store, _direction_turns(args.directions), args.output,
            title=args.title, block_size=args.block_size,
            progress=True, jobs=args.jobs, ao=args.ao, antialias=args.antialias)

    if args.exporter_dir:
        if not args.cache_dir:
            p.error("--cache-dir is required with --exporter-dir")
        for rid in args.regions:
            # Resume: the exported gltf is its own source of truth, so skip
            # regions already on disk (the exporter is the slow Java step).
            gltf = regionmap._gltf_for_region(args.export_root, rid)
            if os.path.exists(gltf) and os.path.getsize(gltf) > 1024:
                print(f"Region {rid} already exported; skipping")
                continue
            print(f"Exporting region {rid} ...")
            export_region(args.exporter_dir, args.cache_dir,
                          args.export_root, rid)

    # One stable anchor for the whole set so per-region builds stitch together
    # (west-most region -> x=0, north-most region -> min z; +z grows south, so
    # the anchor's z reference is the *max* region_y).
    xy = [regionmap.region_xy(r) for r in args.regions]
    anchor = (min(x for x, _ in xy), max(y for _, y in xy))

    # One shared vertical datum across every region (min source-Y, read cheaply
    # from each gltf's POSITION accessor) so regions align on one height reference.
    # Without it each region floors to its own min, which lifts a region that has a
    # basement (e.g. 11570/11571) above its flat neighbours -- the tiling seam the
    # user hit.  Passing the same datum to every build_store call keeps them level.
    ymins = [regionmap.region_ymin(regionmap._gltf_for_region(args.export_root, r))
             for r in args.regions]
    ymins = [y for y in ymins if y is not None]
    y_datum = min(ymins) if ymins else None
    if y_datum is not None:
        print(f"Shared vertical datum: y={y_datum:.4g} (source units)")

    # Voxelize region-by-region, optionally re-rendering for live viewing.
    # Resume: skip regions already recorded as voxelized, and record each one
    # only after it merges into the store.  A region interrupted mid-merge is
    # left unrecorded and simply redone next run -- merge_into_store de-dups by
    # voxel coordinate, so redoing it is harmless.
    done_regions = load_progress(store_dir)
    if done_regions:
        already = sum(1 for r in args.regions if r in done_regions)
        print(f"Resuming: {already}/{len(args.regions)} region(s) already "
              f"voxelized; continuing with the rest")
    rendered = 0
    for rid in args.regions:
        if rid in done_regions:
            continue
        # No gltf yet (export failed/pending) -- leave it unrecorded so a later
        # run with the file present picks it up.
        if not os.path.exists(regionmap._gltf_for_region(args.export_root, rid)):
            print(f"region {rid}: no gltf yet; skipping (will retry on rerun)")
            continue
        regionmap.build_store([rid], args.export_root, store_dir,
                              region_voxels=args.region_voxels,
                              chunk=args.chunk, anchor=anchor,
                              y_datum=y_datum, progress=True)
        done_regions.add(rid)
        save_progress(store_dir, done_regions)
        rendered += 1
        if args.render_every and rendered % args.render_every == 0:
            print(f"-- re-rendering after {rendered} new region(s) --")
            render()

    print("Rendering final map ...")
    render()
    print(f"\nMap written to {args.output}")
    print(f"  cd {args.output} && python -m http.server   # then open http://localhost:8000/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

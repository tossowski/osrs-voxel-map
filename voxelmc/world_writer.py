"""Write a :class:`~voxelmc.voxelmodel.VoxelModel` into a Minecraft world.

This is a cleaned-up port of the original ``worldedit/main.py``.  It targets the
**Cubic Chunks** save format (``.3dr`` region files, 16x16 chunks of 256 height
each) used by the CubicChunksMapViewer world, which is what lets a model be
arbitrarily tall.

What it does:
    1. Unzip the bundled empty ``defaultworld`` into the destination.
    2. Bucket voxels by region (coord // 256) and chunk (coord // 16).
    3. For each region, copy the ``default.3dr`` template and, for each touched
       chunk, load the template chunk NBT, stamp blocks in, and write it back.

Per-voxel *colour in-game* depends on the user's specific colour-block mod (the
prior art used OpenBlocks "canvas" tile entities -- see ``worldedit/model.py``);
by default we place a single solid ``block_id`` so the shape is visible in-game.
The faithfully-coloured output is the isometric map, not the in-world blocks.
"""

from __future__ import annotations

import io
import gzip
import os
import shutil
import zipfile

import numpy as np

from .nbt import NBTFileReader, MCRFileReader

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
_WORLD_ZIP = os.path.join(_DATA, "defaultworld.zip")
_REGION_TEMPLATE = os.path.join(_DATA, "default.3dr")
_CHUNK_TEMPLATE = os.path.join(_DATA, "default_chunk.gz")

REGION_SIZE = 256   # blocks per region edge
CHUNK_SIZE = 16     # blocks per chunk edge


def _default_chunk_bytes() -> bytes:
    with open(_CHUNK_TEMPLATE, "rb") as f:
        return f.read()


def write_world(model, world_dir: str, start=(0, 4, 0), block_id: int = 1,
                progress: bool = True) -> str:
    """Write ``model`` into a fresh Cubic Chunks world at ``world_dir``.

    start    : (x, y, z) block offset of the model's origin corner.
    block_id : numeric block id to place for every voxel (default 1 = stone).
    Returns the path to the region3d folder that was written.
    """
    coords = model.coords + np.asarray(start, dtype=np.int64)

    # --- bucket voxels: region -> chunk -> list of (lx, ly, lz) ---------
    buckets: dict[tuple, dict[tuple, list]] = {}
    for (x, y, z) in coords:
        x, y, z = int(x), int(y), int(z)
        region = (x // REGION_SIZE, y // REGION_SIZE, z // REGION_SIZE)
        chunk = (x // CHUNK_SIZE, y // CHUNK_SIZE, z // CHUNK_SIZE)
        buckets.setdefault(region, {}).setdefault(chunk, []).append(
            (x % CHUNK_SIZE, y % CHUNK_SIZE, z % CHUNK_SIZE))

    # --- lay down an empty world ----------------------------------------
    if progress:
        print(f"Creating world at {world_dir} ...")
    os.makedirs(world_dir, exist_ok=True)
    with zipfile.ZipFile(_WORLD_ZIP, "r") as zf:
        zf.extractall(world_dir)
    region_folder = os.path.join(world_dir, "region3d")
    os.makedirs(region_folder, exist_ok=True)

    template = _default_chunk_bytes()
    block_lo = block_id & 0xFF          # low 8 bits live in Blocks
    block_hi = (block_id >> 8) & 0x0F   # high 4 bits live in Add

    regions = buckets.items()
    if progress:
        try:
            from tqdm import tqdm
            regions = tqdm(list(regions), desc="Regions", unit="region")
        except ImportError:
            pass

    for region, chunks in regions:
        region_path = os.path.join(region_folder, f"{region[0]}.{region[1]}.{region[2]}.3dr")
        shutil.copy(_REGION_TEMPLATE, region_path)
        mcr = MCRFileReader(open(region_path, "rb+"))

        for chunk, voxels in chunks.items():
            reader = NBTFileReader(io.BytesIO(template), is_gzip=True)
            _, root = reader.read_all()
            data = (None, root)
            section = root["Level"]["Sections"][0]

            blocks = np.frombuffer(section["Blocks"], dtype=np.uint8).astype(np.uint16).reshape((16, 16, 16))
            meta = _expand_nibbles(np.frombuffer(section["Data"], dtype=np.uint8).reshape((16, 16, 8)))
            add = np.zeros((16, 16, 16), dtype=np.uint8)

            for (lx, ly, lz) in voxels:
                # template arrays are indexed [y, z, x]
                blocks[ly, lz, lx] = block_lo
                meta[ly, lz, lx] = 0
                add[ly, lz, lx] = block_hi

            section["Blocks"] = blocks.astype(np.uint8).flatten().tobytes()
            section["Data"] = _pack_nibbles(meta)
            section["Add"] = _pack_nibbles(add)

            root["Level"]["x"], root["Level"]["y"], root["Level"]["z"] = chunk
            root["Level"]["populated"] = 0
            root["Level"]["fullyPopulated"] = 0
            root["Level"]["Entities"] = []

            payload = reader.generate_byte_representation(data)
            buf = io.BytesIO()
            with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
                gz.write(payload)
            mcr.write_chunk(*chunk, buf.getvalue())

        mcr.close()

    if progress:
        print(f"Wrote {len(buckets)} region file(s) to {region_folder}")
    return region_folder


def _expand_nibbles(packed: np.ndarray) -> np.ndarray:
    """(16,16,8) packed nibble array -> (16,16,16) byte array."""
    out = np.empty((16, 16, 16), dtype=np.uint8)
    out[:, :, ::2] = packed & 0x0F
    out[:, :, 1::2] = (packed & 0xF0) >> 4
    return out


def _pack_nibbles(expanded: np.ndarray) -> bytes:
    """(16,16,16) byte array -> packed (16,16,8) nibble bytes."""
    packed = (expanded[:, :, ::2] & 0x0F) | ((expanded[:, :, 1::2] & 0x0F) << 4)
    return packed.astype(np.uint8).flatten().tobytes()

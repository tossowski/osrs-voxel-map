"""On-disk voxel chunk store -- the staging area for the chunked pipeline.

A large model can't be held in memory all at once (coords + colours + the
face-culling occupancy set all scale with the voxel count).  The chunked pipeline
instead voxelizes the model one spatial chunk at a time and writes each chunk's
voxels here; the streaming tile renderer then reads only the handful of chunks it
needs for each output band.  This trades disk + time for bounded memory, so map
size is limited by disk, not RAM.

Layout::

    <root>/meta.json          # pitch, chunk edge, global voxel bounds
    <root>/{cx}_{cz}.npz      # one file per occupied chunk

Chunks partition the **x-z ground plane** (the isometric render plane) into
``chunk``-voxel squares spanning the full ``y`` height; a chunk's key is
``(x // chunk, z // chunk)`` in the global Minecraft-axis voxel grid.  Each file
stores ``coords`` (int32, **global** voxel indices, min corner not necessarily 0)
and ``colors`` (uint8 RGB).
"""

from __future__ import annotations

import glob
import json
import os
from collections import OrderedDict

import numpy as np


class ChunkStore:
    """Read/write per-chunk voxel arrays plus the shared grid metadata."""

    def __init__(self, root: str, pitch: float | None = None, chunk: int = 256,
                 bounds=None, cache_size: int = 64, y_datum=None):
        self.root = root
        self.pitch = pitch
        self.chunk = int(chunk)
        # bounds: (2, 3) int -> [[xmin,ymin,zmin], [xmax,ymax,zmax]] global MC idx.
        self.bounds = None if bounds is None else np.asarray(bounds, dtype=np.int64)
        # Shared vertical datum (source-model Y units) subtracted before gridding,
        # so regions voxelized in separate passes align on one height reference
        # instead of each flooring to its own min (which lifts basement regions).
        self.y_datum = None if y_datum is None else float(y_datum)
        self._keys: set[tuple[int, int]] = set()
        self._cache: "OrderedDict[tuple[int, int], tuple]" = OrderedDict()
        self._cache_max = cache_size
        os.makedirs(root, exist_ok=True)

    # -- writing ---------------------------------------------------------
    def _path(self, cx: int, cz: int) -> str:
        return os.path.join(self.root, f"{cx}_{cz}.npz")

    def write_chunk(self, cx: int, cz: int, coords: np.ndarray,
                    colors: np.ndarray) -> None:
        """Persist one chunk's voxels (no-op for an empty chunk)."""
        if len(coords) == 0:
            return
        np.savez(self._path(cx, cz),
                 coords=np.ascontiguousarray(coords, dtype=np.int32),
                 colors=np.ascontiguousarray(colors, dtype=np.uint8))
        self._keys.add((int(cx), int(cz)))

    def save_meta(self) -> None:
        meta = {
            "pitch": self.pitch,
            "chunk": self.chunk,
            "bounds": None if self.bounds is None else self.bounds.tolist(),
            "y_datum": self.y_datum,
        }
        with open(os.path.join(self.root, "meta.json"), "w") as f:
            json.dump(meta, f)

    # -- reading ---------------------------------------------------------
    @classmethod
    def open(cls, root: str, cache_size: int = 64) -> "ChunkStore":
        with open(os.path.join(root, "meta.json")) as f:
            meta = json.load(f)
        store = cls(root, pitch=meta.get("pitch"), chunk=meta.get("chunk", 256),
                    bounds=meta.get("bounds"), cache_size=cache_size,
                    y_datum=meta.get("y_datum"))
        store._keys = {cls._key_from_path(p) for p in store._npz_paths()}
        return store

    def _npz_paths(self):
        return glob.glob(os.path.join(self.root, "*_*.npz"))

    @staticmethod
    def _key_from_path(path: str) -> tuple[int, int]:
        cx, cz = os.path.splitext(os.path.basename(path))[0].split("_")
        return (int(cx), int(cz))

    def keys(self):
        """All occupied chunk keys, sorted."""
        return sorted(self._keys)

    def read_chunk(self, cx: int, cz: int):
        """Return ``(coords, colors)`` for a chunk, or ``None`` if empty.

        Uses a small LRU cache so neighbouring render bands -- which revisit the
        same diagonal strip of chunks -- don't re-read them from disk.
        """
        key = (int(cx), int(cz))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        if key not in self._keys:
            return None
        with np.load(self._path(cx, cz)) as data:
            val = (data["coords"].astype(np.int64), data["colors"])
        self._cache[key] = val
        if len(self._cache) > self._cache_max:
            self._cache.popitem(last=False)
        return val

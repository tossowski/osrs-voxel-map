"""The :class:`VoxelModel` -- the common currency of the pipeline.

A VoxelModel is just a set of integer voxel coordinates plus an RGB colour for
each one.  Everything downstream (the isometric renderer and the Minecraft world
writer) consumes a VoxelModel, and everything upstream (the trimesh voxelizer and
the legacy ``x,y,z,r,g,b`` text files) produces one.

Coordinate convention (matches Minecraft):
    * ``x`` runs east,
    * ``y`` runs *up*,
    * ``z`` runs south.
All coordinates are non-negative integers with the model shifted so its minimum
corner sits at the origin.
"""

from __future__ import annotations

import numpy as np


class VoxelModel:
    def __init__(self, coords: np.ndarray, colors: np.ndarray):
        """
        coords : (N, 3) int array of (x, y, z) voxel positions.
        colors : (N, 3) uint8 array of (r, g, b) per voxel.
        """
        coords = np.asarray(coords, dtype=np.int64)
        colors = np.asarray(colors, dtype=np.uint8)
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError("coords must be (N, 3)")
        if colors.shape != coords.shape:
            raise ValueError("colors must match coords shape")

        # Shift so the minimum corner is the origin.
        if len(coords):
            coords = coords - coords.min(axis=0)
        self.coords = coords
        self.colors = colors

    # -- convenience -----------------------------------------------------
    def __len__(self) -> int:
        return len(self.coords)

    @property
    def shape(self) -> tuple[int, int, int]:
        """(width_x, height_y, length_z) bounding box in voxels."""
        if not len(self.coords):
            return (0, 0, 0)
        w, h, l = (self.coords.max(axis=0) + 1).tolist()
        return (w, h, l)

    def occupancy(self) -> set[tuple[int, int, int]]:
        """Set of occupied (x, y, z) tuples -- used for neighbour tests."""
        return {tuple(int(v) for v in c) for c in self.coords}

    def rotated(self, quarter_turns: int) -> "VoxelModel":
        """Return a copy rotated ``quarter_turns`` * 90 degrees about the up (y)
        axis.

        This is how the renderer produces the four cardinal viewpoints: the same
        model seen from each 90 degrees of yaw.  Colours travel with their voxels
        and the result is re-shifted to the origin by ``__init__``.
        """
        k = quarter_turns % 4
        if k == 0:
            return VoxelModel(self.coords.copy(), self.colors.copy())
        x = self.coords[:, 0]
        y = self.coords[:, 1]
        z = self.coords[:, 2]
        if k == 1:        # 90 deg
            nx, nz = z, -x
        elif k == 2:      # 180 deg
            nx, nz = -x, -z
        else:             # 270 deg
            nx, nz = -z, x
        new_coords = np.stack([nx, y, nz], axis=1)
        return VoxelModel(new_coords, self.colors.copy())

    # -- IO --------------------------------------------------------------
    @classmethod
    def from_text(cls, path: str, sep: str | None = None) -> "VoxelModel":
        """Load a legacy ``x, y, z, r, g, b`` voxel text file.

        The historical files use either ``", "`` or ``","`` as a separator;
        passing ``sep=None`` auto-detects per line.
        """
        coords, colors = [], []
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(sep) if sep else line.replace(", ", ",").split(",")
                x, y, z, r, g, b = (int(float(p)) for p in parts[:6])
                coords.append((x, y, z))
                colors.append((r, g, b))
        return cls(np.array(coords), np.array(colors))

    def to_text(self, path: str) -> None:
        with open(path, "w") as f:
            for (x, y, z), (r, g, b) in zip(self.coords, self.colors):
                f.write(f"{x},{y},{z},{r},{g},{b}\n")

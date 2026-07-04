"""voxelmc -- turn textured 3D models into Minecraft-style voxel art.

Pipeline::

    model file  -> voxelizer -> VoxelModel -> isometric    -> interactive map
                                           '-> world_writer -> cubic-chunks world

The most important output is the isometric map (see :mod:`voxelmc.isometric`),
which is rendered directly from the voxel grid and therefore needs no Minecraft
client and no C build of the Overviewer.
"""

from .voxelmodel import VoxelModel

__all__ = ["VoxelModel"]

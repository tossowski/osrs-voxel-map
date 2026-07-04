#!/usr/bin/env python3
"""Convenience launcher: ``python voxelize_model.py MODEL [options]``.

See ``python voxelize_model.py --help`` for all options. This is a thin wrapper
around :mod:`voxelmc.cli`.
"""

from voxelmc.cli import main

if __name__ == "__main__":
    raise SystemExit(main())

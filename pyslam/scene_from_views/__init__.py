"""
* This file is part of PYSLAM
*
* Copyright (C) 2016-present Luigi Freda <luigi dot freda at gmail dot com>
*
* PYSLAM is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* PYSLAM is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with PYSLAM. If not, see <http://www.gnu.org/licenses/>.

Lazy package: names are imported on first access (PEP 562), so `import pyslam.scene_from_views`
(or reading SceneFromViewsType) does not import torch, trimesh or any model package.
"""

from importlib import import_module

# Core names: always importable (an ImportError here is a real error and is raised).
_CORE = {
    "SceneFromViewsType": "scene_from_views_types",
    "SceneFromViewsBase": "scene_from_views_base",
    "SceneFromViewsResult": "scene_from_views_base",
    "scene_from_views_factory": "scene_from_views_factory",
    "SceneFromViewsSession": "scene_from_views_session",
    "SessionCapabilities": "scene_from_views_session",
    "BufferedSession": "scene_from_views_session",
}

# Model backends: optional, they resolve to None when their dependencies are missing
# (the behavior of the former eager `try: import ... except ImportError: X = None`).
_BACKENDS = {
    "SceneFromViewsDepthAnythingV3": "scene_from_views_depth_anything_v3",
    "SceneFromViewsMast3r": "scene_from_views_mast3r",
    "SceneFromViewsMvdust3r": "scene_from_views_mvdust3r",
    "SceneFromViewsVggt": "scene_from_views_vggt",
    "SceneFromViewsVggtRobust": "scene_from_views_vggt_robust",
    "SceneFromViewsDust3r": "scene_from_views_dust3r",
    "SceneFromViewsFast3r": "scene_from_views_fast3r",
    "SceneFromViewsSolv3r": "scene_from_views_solv3r",
    "SceneFromViewsLoopMap": "scene_from_views_loopmap",
}


def __getattr__(name):
    if name in _CORE:
        value = getattr(import_module(f".{_CORE[name]}", __name__), name)
    elif name in _BACKENDS:
        try:
            value = getattr(import_module(f".{_BACKENDS[name]}", __name__), name)
        except ImportError:
            value = None
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value  # cache: __getattr__ is not called again for this name
    return value


def __dir__():
    return sorted(set(globals()) | set(_CORE) | set(_BACKENDS))


__all__ = list(_CORE) + list(_BACKENDS)

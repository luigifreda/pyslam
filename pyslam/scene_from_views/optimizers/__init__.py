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

Lazy package: names are imported on first access (PEP 562), so reading the default optimizer
configs does not import torch or the optimizer implementations.
"""

from importlib import import_module

_NAMES = {
    "SceneOptimizerBase": "scene_optimizer_base",
    "DenseSceneOptimizer": "dense_scene_optimizer",
    "SparseSceneOptimizer": "sparse_scene_optimizer",
    "SceneOptimizerType": "scene_optimizer_config",
    "DEFAULT_DENSE_OPTIMIZER_CONFIG": "scene_optimizer_config",
    "DEFAULT_SPARSE_OPTIMIZER_CONFIG": "scene_optimizer_config",
    "get_default_config": "scene_optimizer_config",
    "scene_optimizer_factory": "scene_optimizer_factory",
    "SceneOptimizerInput": "scene_optimizer_io",
    "SceneOptimizerOutput": "scene_optimizer_io",
    "PairPrediction": "scene_optimizer_io",
    "TSDFPostProcess": "tsdf_postprocess",
}


def __getattr__(name):
    if name not in _NAMES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_NAMES[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_NAMES))


__all__ = list(_NAMES)

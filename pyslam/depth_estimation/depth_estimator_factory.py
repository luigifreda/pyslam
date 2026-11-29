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
*
* Depth estimator wrappers are imported lazily: importing this module only defines
* DepthEstimatorType, and depth_estimator_factory() imports the wrapper of the selected type
* (and its thirdparty package) when it is constructed. A missing optional integration then
* fails with a clear error only when it is selected.
"""

import importlib
import platform

import torch

from pyslam.io.dataset_types import DatasetEnvironmentType
from pyslam.utilities.serialization import SerializableEnum, register_class


@register_class
class DepthEstimatorType(SerializableEnum):
    DEPTH_SGBM = 0  # Depth SGBM (Semi-Global Block Matching) from OpenCV [Stereo, it requires a stereo dataset]
    DEPTH_ANYTHING_V2 = 1  # "Depth Anything V2" [Monocular]
    DEPTH_PRO = 2  # "Depth Pro: Sharp Monocular Metric Depth in Less Than a Second" [Monocular]
    DEPTH_RAFT_STEREO = 3  # "RAFT-Stereo: Multilevel Recurrent Field Transforms for Stereo Matching" [Stereo, it requires a stereo dataset]
    DEPTH_CRESTEREO_MEGENGINE = 4  # "Practical Stereo Matching via Cascaded Recurrent Network with Adaptive Correlation" [Stereo, it requires a stereo dataset]
    # Note: Linking problems under Linux, not supported under mac [WIP] => use DepthEstimatorType.DEPTH_CRESTEREO_PYTORCH
    DEPTH_CRESTEREO_PYTORCH = 5  # "Practical Stereo Matching via Cascaded Recurrent Network with Adaptive Correlation", pytorch implementation [Stereo, it requires a stereo dataset]
    DEPTH_MAST3R = 6  # "Grounding Image Matching in 3D with MASt3R" (CUDA only)
    DEPTH_MVDUST3R = (
        7  # "MV-DUSt3R+: Single-Stage Scene Reconstruction from Sparse Views In 2 Seconds" (CUDA only)
    )
    DEPTH_ANYTHING_V3 = 8  # "Depth Anything V3" [Monocular]
    DEPTH_PRO_2 = 9  # "Depth Pro 2" [Monocular] (model size and streaming mode: Parameters.kDepthPro2*)

    @staticmethod
    def from_string(name: str):
        try:
            return DepthEstimatorType[name]
        except KeyError:
            raise ValueError(f"Invalid DepthEstimatorType: {name}")


# Wrapper class of each type, as "module:class", imported on first use.
kDepthEstimatorWrappers = {
    DepthEstimatorType.DEPTH_SGBM: "pyslam.depth_estimation.depth_estimator_base:DepthEstimatorSgbm",
    DepthEstimatorType.DEPTH_ANYTHING_V2: "pyslam.depth_estimation.depth_estimator_depth_anything_v2:DepthEstimatorDepthAnythingV2",
    DepthEstimatorType.DEPTH_PRO: "pyslam.depth_estimation.depth_estimator_depth_pro:DepthEstimatorDepthPro",
    DepthEstimatorType.DEPTH_RAFT_STEREO: "pyslam.depth_estimation.depth_estimator_raft_stereo:DepthEstimatorRaftStereo",
    DepthEstimatorType.DEPTH_CRESTEREO_MEGENGINE: "pyslam.depth_estimation.depth_estimator_crestereo_megengine:DepthEstimatorCrestereoMegengine",
    DepthEstimatorType.DEPTH_CRESTEREO_PYTORCH: "pyslam.depth_estimation.depth_estimator_crestereo_pytorch:DepthEstimatorCrestereoPytorch",
    DepthEstimatorType.DEPTH_MAST3R: "pyslam.depth_estimation.depth_estimator_mast3r:DepthEstimatorMast3r",
    DepthEstimatorType.DEPTH_MVDUST3R: "pyslam.depth_estimation.depth_estimator_mvdust3r:DepthEstimatorMvdust3r",
    DepthEstimatorType.DEPTH_ANYTHING_V3: "pyslam.depth_estimation.depth_estimator_depth_anything_v3:DepthEstimatorDepthAnythingV3",
    DepthEstimatorType.DEPTH_PRO_2: "pyslam.depth_estimation.depth_estimator_depth_pro_2:DepthEstimatorDepthPro2",
}

# Types whose wrapper takes the inference precision.
kDepthEstimatorsWithPrecision = {
    DepthEstimatorType.DEPTH_ANYTHING_V2,
    DepthEstimatorType.DEPTH_PRO,
    DepthEstimatorType.DEPTH_ANYTHING_V3,
    DepthEstimatorType.DEPTH_PRO_2,
}


class DepthEstimatorUnavailable(ImportError):
    """The selected depth estimator (or its thirdparty package) cannot be imported."""


def load_depth_estimator_class(depth_estimator_type):
    """Import and return the wrapper class of `depth_estimator_type`, without constructing it."""
    if depth_estimator_type not in kDepthEstimatorWrappers:
        raise ValueError(f"Invalid depth estimator type: {depth_estimator_type}")
    module_name, class_name = kDepthEstimatorWrappers[depth_estimator_type].split(":")
    try:
        return getattr(importlib.import_module(module_name), class_name)
    except (ImportError, AttributeError) as e:
        raise DepthEstimatorUnavailable(
            f"{depth_estimator_type.name}: cannot import {class_name} from {module_name}. Check its "
            f"install (scripts/install_thirdparty.sh) and docs/TROUBLESHOOTING.md. Original error: {e!r}"
        ) from e


def depth_estimator_factory(
    depth_estimator_type=DepthEstimatorType.DEPTH_ANYTHING_V2,
    device=None,
    camera=None,
    min_depth=0,  # not used at the moment
    max_depth=50,
    dataset_env_type=DatasetEnvironmentType.OUTDOOR,
    precision=torch.float16,
):
    if (
        depth_estimator_type == DepthEstimatorType.DEPTH_CRESTEREO_MEGENGINE
        and platform.system() == "Darwin"
    ):
        raise ValueError(
            "DepthEstimatorType.DEPTH_CRESTEREO_MEGENGINE is not supported on macOS. Use DepthEstimatorType.DEPTH_CRESTEREO_PYTORCH instead!"
        )
    depth_estimator_class = load_depth_estimator_class(depth_estimator_type)
    kwargs = dict(
        device=device,
        camera=camera,
        min_depth=min_depth,
        max_depth=max_depth,
        dataset_env_type=dataset_env_type,
    )
    if depth_estimator_type in kDepthEstimatorsWithPrecision:
        kwargs["precision"] = precision
    return depth_estimator_class(**kwargs)

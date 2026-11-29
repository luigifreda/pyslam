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
"""

import dataclasses
import os

import cv2
import numpy as np

import pyslam.config as config

config.cfg.set_lib("depth_pro_2")

import torch
import depth_pro_2

from pyslam.config_parameters import Parameters
from pyslam.slam import Camera
from pyslam.io.dataset_types import DatasetEnvironmentType

from .depth_estimator_base import DepthEstimator


kScriptPath = os.path.realpath(__file__)
kScriptFolder = os.path.dirname(kScriptPath)
kRootFolder = kScriptFolder + "/../.."
kDepthPro2CheckpointsFolder = kRootFolder + "/thirdparty/ml_depth_pro_2/checkpoints"


def depth_pro_2_checkpoint_path(uri):
    """Local path (under thirdparty/ml_depth_pro_2/checkpoints) of a Depth Pro 2 checkpoint URL."""
    return os.path.normpath(os.path.join(kDepthPro2CheckpointsFolder, uri.rsplit("/", 1)[-1]))


def depth_pro_2_model_config(model_name, use_fov):
    """The upstream preset `model_name`, loading its weights from the local checkpoints folder.

    The focal-length (FOV) estimator is built only when `use_fov` is set: with a calibrated camera
    the focal length is known, so neither its 94 MB of weights nor its forward pass are needed.
    """
    if model_name not in depth_pro_2.PRESETS:
        raise ValueError(
            f"DepthEstimatorDepthPro2: unknown model {model_name!r}, choose one of {', '.join(depth_pro_2.PRESETS)}"
        )
    preset = depth_pro_2.PRESETS[model_name]
    return dataclasses.replace(
        preset,
        checkpoint_uri=depth_pro_2_checkpoint_path(preset.checkpoint_uri),
        fov_checkpoint_uri=(
            depth_pro_2_checkpoint_path(preset.fov_checkpoint_uri) if use_fov else None
        ),
    )


def to_rgb_uint8(image):
    """pySLAM images (BGR, BGRA or grayscale uint8) as the RGB (H, W, 3) uint8 array Depth Pro 2 takes."""
    if image.dtype != np.uint8:
        raise TypeError(f"DepthEstimatorDepthPro2: expected a uint8 image, got {image.dtype}")
    if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    raise ValueError(f"DepthEstimatorDepthPro2: unsupported image shape {image.shape}")


# Monocular metric depth estimator using Depth Pro 2 (https://github.com/apple-aiml-research/ml-depth-pro-2).
# Single-image mode (default): each infer() call is independent, as needed for keyframes.
# Streaming mode: consecutive infer() calls form one video, and each frame also attends the
# previous `stream_window - 1` frames (unbuffered, causal), which gives temporally consistent
# depth. Use it only when infer() is called on consecutive frames, and call reset_stream() when
# the sequence restarts.
class DepthEstimatorDepthPro2(DepthEstimator):
    def __init__(
        self,
        device=None,
        camera: Camera = None,
        min_depth=0,
        max_depth=50,
        dataset_env_type=DatasetEnvironmentType.OUTDOOR,
        precision=None,
        model_name=None,
        streaming=None,
        stream_window=None,
    ):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        device = torch.device(device)
        model_name = Parameters.kDepthPro2ModelName if model_name is None else model_name
        streaming = Parameters.kDepthPro2Streaming if streaming is None else streaming
        stream_window = (
            Parameters.kDepthPro2StreamingWindow if stream_window is None else stream_window
        )
        if device.type == "cpu":
            # bfloat16/float16 autocast is slow or unsupported on the CPU
            precision = torch.float32
        elif precision is None:
            precision = torch.bfloat16  # as Depth Pro 2 was trained and evaluated
        print(
            f"DepthEstimatorDepthPro2: model {model_name}, device {device}, precision {precision}, streaming {streaming}"
        )

        # the FOV head estimates the focal length when it is unknown
        use_fov = camera is None or getattr(camera, "fx", None) is None
        model_config = depth_pro_2_model_config(model_name, use_fov)
        from pyslam.visual_models.legacy_weights import ensure_legacy_weights

        ensure_legacy_weights(model_config.checkpoint_uri)  # downloaded on first use
        if model_config.fov_checkpoint_uri is not None:
            ensure_legacy_weights(model_config.fov_checkpoint_uri)
        model, transform = depth_pro_2.create_model_and_transforms(
            model_config, device=device, precision=precision
        )
        super().__init__(
            model,
            transform,
            device,
            camera=camera,
            min_depth=min_depth,
            max_depth=max_depth,
            dataset_env_type=dataset_env_type,
            precision=precision,
        )
        self.model_name = model_name
        self.streaming = streaming
        self.stream_window = stream_window
        self.stream = None
        self.stream_frame_shape = None
        self.focal_length_px = None  # focal length [px] used by the last inference

    # Focal length in pixels of `image`, from the camera (scaled if the image was resized), or None.
    def focal_length_for(self, image):
        if self.camera is None or getattr(self.camera, "fx", None) is None:
            return None
        fx = float(self.camera.fx)
        if self.camera.width:
            fx *= image.shape[1] / float(self.camera.width)
        return fx

    # Start a new video: the next streamed frame does not attend the frames seen so far.
    def reset_stream(self):
        self.stream = None
        self.stream_frame_shape = None

    def _infer_streaming(self, x, f_px):
        if self.stream is not None and self.stream_frame_shape != tuple(x.shape):
            self.reset_stream()  # a stream takes frames of one size
        if self.stream is None:
            self.stream = self.model.stream(window=self.stream_window, f_px=f_px, mode="unbuffered")
            self.stream_frame_shape = tuple(x.shape)
        predictions = self.stream.step(x)  # unbuffered: the prediction of this frame, at once
        assert len(predictions) == 1
        return predictions[0]

    # Return the predicted depth map [m] (0 where invalid) and the point cloud (None)
    def infer(self, image, image_right=None):
        f_px = self.focal_length_for(image)
        x = self.transform(to_rgb_uint8(image))
        if self.streaming:
            prediction = self._infer_streaming(x, f_px)
        else:
            prediction = self.model.infer(x, f_px=f_px)
        focal_length_px = prediction["focallength_px"]
        self.focal_length_px = None if focal_length_px is None else float(focal_length_px)
        depth = prediction["depth"].float().cpu().numpy()
        # Depth is infinite where infinitely far (e.g. sky): mark it invalid, as other estimators do.
        depth[~np.isfinite(depth) | (depth <= 0)] = 0.0
        self.depth_map = depth.astype(np.float32, copy=False)
        return self.depth_map, None

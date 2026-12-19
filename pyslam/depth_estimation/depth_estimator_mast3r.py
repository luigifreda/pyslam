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

import argparse
import cv2
import numpy as np
import os

import pyslam.config as config

config.cfg.set_lib("mast3r")

import torch

from pyslam.slam import Camera
from pyslam.io.dataset_types import DatasetEnvironmentType
from pyslam.utilities.dust3r import (
    dust3r_preprocess_images,
)  # , invert_dust3r_preprocess_depth
from pyslam.utilities.depth import img_from_depth, PointCloud, point_cloud_to_depth

from .depth_estimator_base import DepthEstimator, bgr_to_rgb

from mast3r.model import AsymmetricMASt3R
from dust3r.inference import inference
from dust3r.utils.device import to_numpy


kScriptPath = os.path.realpath(__file__)
kScriptFolder = os.path.dirname(kScriptPath)
kRootFolder = kScriptFolder + "/../.."
kMast3rFolder = kRootFolder + "/thirdparty/mast3r"
kResultsFolder = kRootFolder + "/results/mast3r"

model_name = kMast3rFolder + "/checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"


# Mono/Stereo Depth estimator using the MAST3R model.
# NOTE: See the examples examples/dust3r/example_mast3r_2images.py, examples/dust3r/example_mast3r.py
class DepthEstimatorMast3r(DepthEstimator):
    def __init__(
        self,
        device=None,
        camera: Camera = None,
        min_depth=0,
        max_depth=50,
        inference_size=512,  # choices=[512, 224]
        min_conf_thr=10,  # percentage of the max confidence value
        dataset_env_type=DatasetEnvironmentType.OUTDOOR,
    ):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            print("DepthEstimatorMast3r: Using CUDA")
        else:
            print("DepthEstimatorMast3r: Using CPU")

        self.inference_size = inference_size
        self.min_conf_thr = min_conf_thr

        # Load model and preprocessing transform
        from pyslam.visual_models.legacy_weights import ensure_legacy_weights

        # The checkpoint holds an argparse.Namespace, which torch.load refuses by default since
        # PyTorch 2.6 (weights_only=True) unless it is allowlisted.
        with torch.serialization.safe_globals([argparse.Namespace]):
            model = AsymmetricMASt3R.from_pretrained(ensure_legacy_weights(model_name))
        model = model.to(device).eval()
        transform = None
        super().__init__(
            model,
            transform,
            device,
            camera=camera,
            min_depth=min_depth,
            max_depth=max_depth,
            dataset_env_type=dataset_env_type,
        )

    # Return the predicted depth map and the point cloud (if any)
    def infer(self, image, image_right=None):
        images = []
        if image_right is None:
            images = [image, image]
        else:
            images = [image, image_right]
        images = [bgr_to_rgb(img) for img in images]  # the model expects RGB
        images = dust3r_preprocess_images(images, self.inference_size)

        # get inference output
        output = inference([tuple(images)], self.model, self.device, batch_size=1, verbose=False)

        # extract 3D points
        pts3d = [output["pred1"]["pts3d"][0]]  # + [output['pred2']['pts3d_in_other_view'][0]]
        pts3d = to_numpy(pts3d)

        # extract rgb images
        rgb_imgs = [output["view1"]["img"]]  # + [output['view2']['img']]
        for i in range(len(rgb_imgs)):
            rgb_imgs[i] = (rgb_imgs[i] + 1) / 2
            rgb_imgs[i] = rgb_imgs[i].squeeze(0).permute(1, 2, 0).cpu().numpy()

        # extract predicted confidence
        conf = [output["pred1"]["conf"][0]]  # + [output['pred2']['conf'][0]]
        conf_vec = torch.stack([x.reshape(-1) for x in conf])  # get a monodimensional vector
        conf_sorted = conf_vec.reshape(-1).sort()[0]
        conf_thres = conf_sorted[int(conf_sorted.shape[0] * float(self.min_conf_thr) * 0.01)]
        print(f"confidence threshold: {conf_thres}")
        mask = [x >= conf_thres for x in conf]

        # extract first image depth with mask
        h, w = rgb_imgs[0].shape[0:2]
        valid_first = mask[0].reshape(h, w)

        intrinsics = self.camera.K
        # Extract valid 3D points
        pts3d1_flat = pts3d[0][valid_first].reshape(-1, 3)  # (N, 3)
        # Project 3D points to 2D image plane and get a depth map
        depth_prediction_project = point_cloud_to_depth(
            pts3d1_flat, intrinsics, image.shape[1], image.shape[0]
        )

        pts3d_first = pts3d[0][valid_first]
        color_first = rgb_imgs[0][valid_first]

        return depth_prediction_project, PointCloud(pts3d_first, color_first)

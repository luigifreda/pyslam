import sys
import os
import cv2
import numpy as np
import torch

import pyslam.config as config

config.cfg.set_lib("xfeat")

from modules.xfeat import XFeat
from threading import RLock

from .feature_base import BaseFeature2D
from pyslam.utilities.logging import Printer


kVerbose = True


def convert_superpts_to_keypoints(pts, scores, size=1):
    kps = []
    if pts is not None and len(pts) > 0:
        # convert matrix [Nx2] of pts into list of keypoints, keeping sub-pixel coordinates
        # (a former int() truncation moved keypoints by up to 1 px towards the origin)
        kps = list(cv2.KeyPoint.convert(np.ascontiguousarray(pts, dtype=np.float32).reshape(-1, 2),
                                        size=float(size), response=1.0))
    return kps


def xfeat_to_opencv_coordinates(pts, height, width):
    """XFeat detects on the image resized to multiples of 32 and rescales the integer pixel indices
    by s = W / W' (x * s). With pixel centers at integers (OpenCV), index x maps to (x + 0.5) * s - 0.5,
    i.e. x * s + 0.5 * (s - 1): at most a few hundredths of a pixel, applied for exactness."""
    sw = width / float((width // 32) * 32)
    sh = height / float((height // 32) * 32)
    return pts + np.array([0.5 * (sw - 1.0), 0.5 * (sh - 1.0)], dtype=np.float32)


def transpose_des(des):
    if des is not None:
        return des.T
    else:
        return None


class CVWrapper:
    def __init__(self, mtd):
        self.mtd = mtd

    def detectAndCompute(self, x, mask=None):
        return self.mtd.detectAndCompute(torch.tensor(x).unsqueeze(0).float().unsqueeze(0))[0]


class XFeat2D(BaseFeature2D):
    def __init__(self, num_features=2000):
        self.lock = RLock()

        print("====>XFeat")
        # This class runs the SuperPoint network and processes its outputs.
        self.xfeat = XFeat(top_k=num_features)
        from pyslam.utilities.torch_compile import compile_module_forward

        compile_module_forward(self.xfeat.net, "XFeat")  # opt-in (PYSLAM_TORCH_COMPILE=1)

        self.pts = []
        self.kps = []
        self.des = []
        self.heatmap = []
        self.frame = None
        self.frameFloat = None
        self.keypoint_size = 30  # just a representative size for visualization and in order to convert extracted points to cv2.KeyPoint

    def setMaxFeatures(
        self, num_features
    ):  # use the cv2 method name for extractors (see https://docs.opencv.org/4.x/db/d95/classcv_1_1ORB.html#aca471cb82c03b14d3e824e4dcccf90b7)
        self.xfeat.top_k = num_features

    # Compute both keypoints and descriptors
    def detectAndCompute(self, frame, mask=None):  # mask is a fake input
        with self.lock:
            # self.frame = frame

            # self.frameFloat  = (frame.astype('float32') / 255.)
            current = CVWrapper(self.xfeat).detectAndCompute(frame)
            kpts, descs = current["keypoints"].cpu().numpy(), current["descriptors"].cpu().numpy()
            kpts = xfeat_to_opencv_coordinates(kpts, frame.shape[0], frame.shape[1])
            # print(kpts.shape, descs.shape)
            self.pts, self.des = kpts, descs

            # N.B.: pts are - 3xN numpy array with corners [x_i, y_i, confidence_i]^T.
            # print('pts: ', self.pts.T)
            self.kps = convert_superpts_to_keypoints(self.pts, scores=1, size=self.keypoint_size)
            # print(self.kps)
            # print(1/(time.time()-time0))
            # if kVerbose:
            # print('detector: SUPERPOINT, #features: ', len(self.kps), ', frame res: ', frame.shape[0:2])
            # print (self.kps,self.des.shape)
            return self.kps, self.des

    # Return descriptors if available otherwise call detectAndCompute()
    def compute(self, frame, kps=None, mask=None):  # kps is a fake input, mask is a fake input
        with self.lock:
            if self.frame is not frame:
                Printer.orange(
                    "WARNING: XFeat2D is recomputing both kps and des on last input frame",
                    frame.shape,
                )
                self.detectAndCompute(frame)
            return self.kps, self.des

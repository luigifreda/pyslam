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
* Depth Pro 2 through the pySLAM depth estimator factory.
*
*   python examples/depth_estimation/example_depth_pro_2.py                 # the sample photo
*   python examples/depth_estimation/example_depth_pro_2.py --video         # the sample video, streamed
*   python examples/depth_estimation/example_depth_pro_2.py -i img.png -m depthpro2-s
*
* Without a camera, the focal length is estimated by the model. In pySLAM pipelines the camera
* is passed to the factory and its fx is used instead.
"""

import argparse
import os
import time

import cv2
import numpy as np

from pyslam.config_parameters import Parameters
from pyslam.depth_estimation.depth_estimator_factory import (
    DepthEstimatorType,
    depth_estimator_factory,
)
from pyslam.utilities.depth import img_from_depth

kRootFolder = os.path.realpath(os.path.join(os.path.dirname(__file__), "../.."))
kAssets = kRootFolder + "/thirdparty/ml_depth_pro_2/assets"


def show(image, depth, max_depth, wait):
    depth_img = img_from_depth(depth, img_min=0, img_max=max_depth)
    if depth_img.ndim == 2:
        depth_img = cv2.cvtColor(depth_img, cv2.COLOR_GRAY2BGR)
    cv2.imshow("Depth Pro 2: image | depth (black = invalid/sky)", np.hstack([image, depth_img]))
    return cv2.waitKey(wait) & 0xFF


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-i", "--input", default=None, help="image or video (default: the Depth Pro 2 samples)")
    parser.add_argument("--video", action="store_true", help="read the input as a video, in streaming mode")
    parser.add_argument("-m", "--model", default=Parameters.kDepthPro2ModelName,
                        choices=["depthpro2-s", "depthpro2-b", "depthpro2-l", "depthpro2-h"])
    parser.add_argument("--width", type=int, default=960, help="resize frames to this width (0: keep)")
    parser.add_argument("--max-depth", type=float, default=50.0, help="max depth [m] of the color map")
    args = parser.parse_args()

    Parameters.kDepthPro2ModelName = args.model
    Parameters.kDepthPro2Streaming = args.video  # consecutive frames: temporally consistent depth
    estimator = depth_estimator_factory(DepthEstimatorType.DEPTH_PRO_2, camera=None, max_depth=args.max_depth)

    def resize(image):
        if args.width and image.shape[1] != args.width:
            height = round(image.shape[0] * args.width / image.shape[1])
            image = cv2.resize(image, (args.width, height), interpolation=cv2.INTER_AREA)
        return image

    if not args.video:
        image = resize(cv2.imread(args.input or kAssets + "/example.jpg"))
        start = time.time()
        depth, _ = estimator.infer(image)
        print(f"inference: {time.time() - start:.2f} s (first call includes warm-up), "
              f"focal length {estimator.focal_length_px:.1f} px, valid {np.mean(depth > 0):.1%}")
        show(image, depth, args.max_depth, 0)
    else:
        capture = cv2.VideoCapture(args.input or kAssets + "/example.mp4")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame = resize(frame)
            start = time.time()
            depth, _ = estimator.infer(frame)
            print(f"frame: {1000 * (time.time() - start):.0f} ms, focal length {estimator.focal_length_px:.1f} px")
            if show(frame, depth, args.max_depth, 1) == ord("q"):
                break
        estimator.reset_stream()
    cv2.destroyAllWindows()

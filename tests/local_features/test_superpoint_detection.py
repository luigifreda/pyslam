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
* SuperPoint detects enough keypoints on low-texture frames for the stereo/RGB-D initializer.
"""

import unittest
from pathlib import Path

import cv2

import pyslam.config  # noqa: F401  (native library paths)
from pyslam.config_parameters import Parameters

ROOT = Path(__file__).resolve().parents[2]
TUM_FRAMES = sorted((ROOT / "data/test_data/tum_office").glob("*.png"))[:2]


@unittest.skipUnless((ROOT / "thirdparty/superpoint/superpoint_v1.pth").is_file() and TUM_FRAMES,
                     "SuperPoint weights or TUM test frames missing")
class SuperPointDetectionTest(unittest.TestCase):
    def test_tum_frames_have_enough_keypoints_to_initialize(self):
        from pyslam.local_features.feature_superpoint import SuperPointFeature2D

        extractor = SuperPointFeature2D(do_cuda=False)
        for path in TUM_FRAMES:
            with self.subTest(frame=path.name):
                kps, des = extractor.detectAndCompute(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))
                # the demo threshold 0.015 gave ~350 keypoints on these frames
                self.assertGreater(len(kps), Parameters.kInitializerNumMinFeaturesStereo + 100)
                self.assertEqual(len(des), len(kps))


if __name__ == "__main__":
    unittest.main()

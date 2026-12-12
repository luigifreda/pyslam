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
* Keypoint coordinates follow the OpenCV convention (pixel centers at integer coordinates), as
* the camera intrinsics do. Conversions of the wrappers whose upstream code uses another
* convention or truncated coordinates: SuperPoint, XFeat, DeDoDe, RoMa/tiny-RoMa (see
* benchmarking/benchmarks/visual_models/fixes-ledger.md).
"""

import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

import pyslam.config  # noqa: F401  (native library paths)

ROOT = Path(__file__).resolve().parents[2]
IMAGES = ROOT / "data/test_data"


def rotation_offsets(points_fn, img):
    """Median offset of mutual nearest keypoints of an image and of its 180-degree rotation,
    mapped back with (x, y) -> (W - 1 - x, H - 1 - y): 0 for OpenCV coordinates, +1 for keypoints
    that are half a pixel off."""
    from scipy.spatial import cKDTree

    h, w = img.shape[:2]
    a = points_fn(img)
    b = points_fn(np.ascontiguousarray(img[::-1, ::-1]))
    b = np.stack([w - 1 - b[:, 0], h - 1 - b[:, 1]], 1)
    da, ia = cKDTree(b).query(a)
    _, ib = cKDTree(a).query(b)
    mutual = (ib[ia] == np.arange(len(a))) & (da < 2.0)
    return np.median(a[mutual] - b[ia[mutual]], axis=0), int(mutual.sum())


class SuperPointConventionTest(unittest.TestCase):
    def test_heatmap_indices_are_kept_unshifted(self):
        from pyslam.local_features.feature_superpoint import convert_superpts_to_keypoints

        pts = np.array([[0.0, 0.0, 0.9], [10.0, 20.0, 0.5]])  # (x, y, confidence) rows
        kps = convert_superpts_to_keypoints(pts, size=20)
        np.testing.assert_array_equal([k.pt for k in kps], [[0.0, 0.0], [10.0, 20.0]])
        self.assertAlmostEqual(kps[0].response, 0.9, places=6)

    @unittest.skipUnless((ROOT / "thirdparty/superpoint/superpoint_v1.pth").is_file(), "SuperPoint weights missing")
    def test_rotation_equivariance_shows_no_half_pixel_offset(self):
        from pyslam.local_features.feature_superpoint import SuperPointFeature2D

        extractor = SuperPointFeature2D(do_cuda=False)
        gray = cv2.imread(str(IMAGES / "kitti06-12.png"), cv2.IMREAD_GRAYSCALE)
        offset, n = rotation_offsets(
            lambda img: np.array([k.pt for k in extractor.detectAndCompute(img)[0]], np.float32), gray)
        self.assertGreater(n, 200)
        np.testing.assert_allclose(offset, [0.0, 0.0], atol=0.25)  # a half-pixel offset gives 1.0


class XFeatConventionTest(unittest.TestCase):
    def test_sub_pixel_coordinates_are_not_truncated(self):
        from pyslam.local_features.feature_xfeat import convert_superpts_to_keypoints

        kps = convert_superpts_to_keypoints(np.array([[10.75, 3.25], [0.5, 99.9]], np.float32), scores=1, size=30)
        np.testing.assert_allclose([k.pt for k in kps], [[10.75, 3.25], [0.5, 99.9]], rtol=0, atol=1e-5)
        self.assertEqual(kps[0].size, 30)
        self.assertEqual(convert_superpts_to_keypoints(np.zeros((0, 2), np.float32), scores=1), [])

    def test_rescaling_from_the_multiple_of_32_input_maps_pixel_centers(self):
        from pyslam.local_features.feature_xfeat import xfeat_to_opencv_coordinates

        # 640x480 is already a multiple of 32: unchanged
        pts = np.array([[5.0, 7.0]], np.float32)
        np.testing.assert_array_equal(xfeat_to_opencv_coordinates(pts, 480, 640), pts)
        # KITTI 1241x376 -> XFeat input 1216x352: index x is at (x + 0.5) * s - 0.5
        sw, sh = 1241 / 1216, 376 / 352
        idx = np.array([[0.0, 0.0], [1215.0, 351.0]], np.float32)
        upstream = idx * np.array([sw, sh], np.float32)  # XFeat's own x * s
        expected = (idx + 0.5) * np.array([sw, sh]) - 0.5
        np.testing.assert_allclose(xfeat_to_opencv_coordinates(upstream, 376, 1241), expected, atol=1e-4)
        # the last input pixel covers the last ~1.02 x 1.07 original pixels: its center is ~0.01-0.03 px inside
        np.testing.assert_allclose(expected[-1], [1240.0, 375.0], atol=0.05)


    def test_detect_and_compute_returns_corrected_sub_pixel_keypoints(self):
        import threading
        from unittest.mock import patch

        from pyslam.local_features import feature_xfeat

        upstream = np.array([[10.25, 20.75], [1215.0 * 1241 / 1216, 0.0]], np.float32)  # XFeat's x * s

        class FakeWrapper:
            def __init__(self, xfeat):
                pass

            def detectAndCompute(self, frame):
                return {"keypoints": torch.from_numpy(upstream), "descriptors": torch.ones(2, 64)}

        extractor = feature_xfeat.XFeat2D.__new__(feature_xfeat.XFeat2D)  # no model needed
        extractor.xfeat, extractor.lock, extractor.keypoint_size = None, threading.RLock(), 30
        with patch.object(feature_xfeat, "CVWrapper", FakeWrapper):
            kps, des = extractor.detectAndCompute(np.zeros((376, 1241, 3), np.uint8))
        expected = feature_xfeat.xfeat_to_opencv_coordinates(upstream, 376, 1241)
        np.testing.assert_allclose([k.pt for k in kps], expected, atol=1e-4)
        self.assertNotEqual(kps[0].pt[0], int(kps[0].pt[0]))  # not truncated
        self.assertEqual(len(des), 2)


class KeyNetConventionTest(unittest.TestCase):
    def test_laf_centers_keep_their_sub_pixel_coordinates(self):
        import kornia.feature as KF

        from pyslam.local_features.feature_keynet import KeyNetDescFeature2D
        from pyslam.local_features.feature_keynet_affnet_hardnet import KeyNetAffNetHardNetFeature2D

        # kornia: integer score-map indices at full resolution, x * s on the pyramid levels
        centers = torch.tensor([[[12.0, 7.0], [10.6066, 31.8198]]])
        lafs = KF.laf_from_center_scale_ori(centers, torch.ones(1, 2, 1, 1), torch.zeros(1, 2, 1))
        for cls in (KeyNetDescFeature2D, KeyNetAffNetHardNetFeature2D):
            with self.subTest(cls=cls.__name__):
                extractor = cls.__new__(cls)  # no model needed
                kps = extractor.convert_to_keypoints(lafs, np.array([0.5, 0.25]), size=32)
                np.testing.assert_allclose([k.pt for k in kps], centers[0].numpy(), atol=1e-4)
                self.assertEqual([k.response for k in kps], [0.5, 0.25])
                one = extractor.convert_to_keypoints(lafs[:, :1])  # one keypoint, no responses
                self.assertEqual((len(one), one[0].response), (1, 1.0))


class _FakeDeDoDe:
    def __call__(self, tensor, n):
        h, w = tensor.shape[-2:]
        # kornia: score-map cell i -> i + 0.5 (dedode_denormalize_pixel_coordinates)
        keypoints = torch.tensor([[[0.5, 0.5], [w - 0.5, h - 0.5]]])
        return keypoints, torch.ones(1, 2), torch.ones(1, 2, 4)


class DeDoDeConventionTest(unittest.TestCase):
    def test_corner_convention_is_shifted_to_pixel_centers(self):
        from pyslam.local_features.feature_dedode import DeDoDeFeature2D

        extractor = DeDoDeFeature2D.__new__(DeDoDeFeature2D)  # no model download
        extractor.model, extractor.device, extractor.num_features = _FakeDeDoDe(), torch.device("cpu"), 2
        keypoints, _ = extractor._extract(np.zeros((40, 60, 3), np.uint8))
        np.testing.assert_allclose(keypoints, [[0.0, 0.0], [59.0, 39.0]])


class _FakeRomatch:
    def match(self, *args, **kwargs):
        return None, None

    def sample(self, warp, certainty, num):
        # normalized grid coordinates of cell 0 and of the last cell of a 60x40 image
        return torch.tensor([[-1 + 1 / 60, -1 + 1 / 40, 1 - 1 / 60, 1 - 1 / 40]]), torch.ones(1)

    def to_pixel_coordinates(self, coords, h0, w0, h1, w1):  # romatch's formula
        def px(c, h, w):
            return torch.stack((w / 2 * (c[..., 0] + 1), h / 2 * (c[..., 1] + 1)), -1)
        return px(coords[..., :2], h0, w0), px(coords[..., 2:], h1, w1)


class DetectorFreeConventionTest(unittest.TestCase):
    def test_roma_corner_convention_is_shifted_to_pixel_centers(self):
        from pyslam.local_features.feature_matcher_detector_free import RoMaMatcher

        matcher = RoMaMatcher.__new__(RoMaMatcher)  # no model download
        matcher.matcher, matcher.num_samples, matcher.torch_device = _FakeRomatch(), 1, torch.device("cpu")
        matcher._match_warp = lambda img1, img2: (None, None)
        img = np.zeros((40, 60, 3), np.uint8)
        k0, k1, _ = matcher._infer_original(img, img)
        np.testing.assert_allclose(k0.numpy(), [[0.0, 0.0]], atol=1e-5)
        np.testing.assert_allclose(k1.numpy(), [[59.0, 39.0]], atol=1e-5)

    def test_pipeline_maps_to_original_pixel_centers_and_keeps_the_image_border(self):
        from pyslam.local_features.feature_matcher_detector_free import DetectorFreeMatcher
        from pyslam.local_features.feature_matcher import FeatureMatcherTypes

        class FakeMatcher(DetectorFreeMatcher):
            def _infer(self, t0, t1):  # resized-pixel OpenCV coordinates, 1024x512 -> 512x256
                pts = torch.tensor([[0.0, 0.0], [511.0, 255.0], [-0.4, 3.0], [511.4, 3.0], [-0.6, 3.0], [511.6, 3.0]])
                return pts, pts, torch.ones(len(pts))

        matcher = FakeMatcher(matcher_type=FeatureMatcherTypes.LOFTR, device="cpu", max_side=512, conf_threshold=0.0)
        k0, _, _ = matcher.match_points(np.zeros((512, 1024), np.uint8), np.zeros((512, 1024), np.uint8))
        # inside [-0.5, W - 0.5): the first four points; the last two fall outside the image
        np.testing.assert_allclose(k0, [[0.5, 0.5], [1022.5, 510.5], [-0.3, 6.5], [1023.3, 6.5]], atol=1e-4)

    def test_resized_coordinates_map_pixel_centers_to_the_original_image(self):
        from pyslam.local_features.feature_matcher_detector_free import _to_original

        pts = np.array([[0.0, 0.0], [511.0, 255.0]], np.float32)
        np.testing.assert_array_equal(_to_original(pts, (1.0, 1.0)), pts)
        # 1024x512 -> 512x256 (scale 2): resized pixel 0 covers original pixels 0-1 (center 0.5)
        np.testing.assert_allclose(_to_original(pts, (2.0, 2.0)), [[0.5, 0.5], [1022.5, 510.5]])


if __name__ == "__main__":
    unittest.main()

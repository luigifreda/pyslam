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
* FlexGlue keypoint matcher: helpers; the matcher logic, factory/preset wiring and SLAM hooks
* with a fake model (always run); the real model on the CPU (skipped unless its pinned source
* snapshot and weights are cached: python -m pyslam.visual_models install FLEXGLUE).
"""

import os
import unittest
from pathlib import Path

import cv2
import numpy as np

import pyslam.config  # noqa: F401  (native library paths)
from pyslam.local_features import feature_matcher as fm
from pyslam.local_features import feature_matcher_flexglue as ffg

ROOT = Path(__file__).resolve().parents[2]
IMAGES = ROOT / "data/test_data"


class FlexGlueHelpersTest(unittest.TestCase):
    def test_resize_preserves_the_aspect_ratio_with_sides_divisible_by_32(self):
        self.assertEqual(ffg.flexglue_resized_shape(376, 1241, 512), (160, 512))  # KITTI (floor: 128)
        self.assertEqual(ffg.flexglue_resized_shape(480, 640, 512), (384, 512))  # TUM
        self.assertEqual(ffg.flexglue_resized_shape(480, 752, 512), (320, 512))  # EuRoC
        self.assertEqual(ffg.flexglue_resized_shape(1241, 376, 640), (640, 192))  # portrait
        self.assertEqual(ffg.flexglue_resized_shape(10, 2000, 512), (32, 512))  # at least one step
        for h, w in ((376, 1241), (480, 640), (720, 1280), (1080, 1920)):
            rh, rw = ffg.flexglue_resized_shape(h, w, 512)
            self.assertEqual((rh % 32, rw % 32), (0, 0))
            self.assertLessEqual(abs(rh / rw - h / w), 16 / 512 + 1e-9)  # within half a step

    def test_keypoints_from_cv_keypoints_and_arrays(self):
        pts = np.array([[1.25, 2.5], [10.0, 20.75]], np.float32)
        kps = cv2.KeyPoint.convert(pts)
        np.testing.assert_array_equal(ffg.keypoints_to_array(kps), pts)
        np.testing.assert_array_equal(ffg.keypoints_to_array(np.array(kps, dtype=object)), pts)
        np.testing.assert_array_equal(ffg.keypoints_to_array(pts.astype(np.float64)), pts)
        self.assertEqual(ffg.keypoints_to_array([]).shape, (0, 2))
        self.assertEqual(ffg.keypoints_to_array(None).shape, (0, 2))

    def test_opencv_pixel_centers_are_shifted_to_the_corner_convention(self):
        matcher = ffg.FlexGlueMatcher.__new__(ffg.FlexGlueMatcher)  # no model needed
        import torch

        matcher.torch_device = torch.device("cpu")
        pts = np.array([[0.0, 0.0], [99.0, 49.0]], np.float32)
        np.testing.assert_array_equal(matcher._keypoints_tensor(pts)[0].numpy(), pts + 0.5)

    def test_preset_options_are_filtered(self):
        options = ffg.flexglue_options(dict(n_layers=5, long_side=640, num_features=2000, max_side=1024,
                                            detector_type=None, device="cpu"))
        self.assertEqual(options, dict(n_layers=5, long_side=640, device="cpu"))

    def test_feature_cache_is_a_bounded_lru(self):
        rng = np.random.default_rng(0)
        cache = ffg._FeatureCache(2)
        a, b, c = (rng.integers(0, 256, (40, 60, 3), dtype=np.uint8) for _ in range(3))
        cache.put(a, "a")
        cache.put(b, "b")
        self.assertEqual(cache.get(a), "a")  # a is now the most recent
        cache.put(c, "c")  # evicts b
        self.assertIsNone(cache.get(b))
        self.assertEqual((cache.get(a), cache.get(c)), ("a", "c"))
        disabled = ffg._FeatureCache(0)
        disabled.put(c, "c")
        self.assertIsNone(disabled.get(c))
        self.assertEqual(len(disabled), 0)

    def test_feature_cache_is_keyed_on_the_pixel_buffer(self):
        rng = np.random.default_rng(1)
        img = rng.integers(0, 256, (40, 60, 3), dtype=np.uint8)
        cache = ffg._FeatureCache(4)
        cache.put(img, "img")
        # the C++ core passes a new zero-copy array over the same buffer at every call
        self.assertEqual(cache.get(np.ndarray(img.shape, img.dtype, buffer=img.data)), "img")
        self.assertEqual(cache.get(img.view()), "img")
        self.assertIsNone(cache.get(img.copy()))  # same pixels, another buffer
        self.assertIsNone(cache.get(img.reshape(60, 40, 3)))  # same buffer, another shape
        self.assertIsNone(cache.get(img[:, :30]))  # same pointer, another shape and strides
        img[...] = rng.integers(0, 256, img.shape, dtype=np.uint8)  # another image, same buffer
        self.assertIsNone(cache.get(img))
        self.assertEqual(len(cache), 0)  # the stale entry is dropped

    def test_registered_as_a_keypoint_matcher(self):
        from pyslam.local_features.feature_tracker import FeatureTrackerTypes
        from pyslam.visual_models.model_registry import get_spec, spec_for_enum

        spec = get_spec("FLEXGLUE", "pair_matcher")
        self.assertFalse(spec.detector_free)
        self.assertEqual(spec.install_kwargs, (("device", "cpu"),))
        self.assertIs(spec_for_enum(FeatureTrackerTypes.FLEXGLUE), spec)
        self.assertFalse(ffg.FlexGlueMatcher.detector_free)
        self.assertIsNot(ffg.FlexGlueMatcher._match_impl, fm.FeatureMatcher._match_impl)


class _FakeFlexGlue:
    """Stands in for FlexGlue's model: records its inputs. match() maps keypoint i of the first
    image to keypoint i of the second one (also onto padding, to test that it is discarded)."""

    def __init__(self, weights, n_layers, mp, describe, refine, **match_conf):
        self.args = dict(weights=weights, n_layers=n_layers, mp=mp, describe=describe, refine=refine, **match_conf)
        self.described, self.matched = [], []

    def eval(self):
        return self

    def descriptor(self, data, resize):
        import torch

        image = data["image"]
        self.described.append((image.clone(), resize))
        h, w = resize
        return {"features": torch.zeros(1, 4, h // 8, w // 8),
                "image_size": torch.tensor([[image.shape[-1], image.shape[-2]]], dtype=torch.float32)}

    def match(self, d0, d1, sparse):
        import torch

        assert sparse
        self.matched.append((d0["keypoints"].clone(), d1["keypoints"].clone()))
        b, n0 = d0["keypoints"].shape[:2]
        matches0 = torch.arange(n0).expand(b, -1).clone()
        matches0[matches0 >= d1["keypoints"].shape[1]] = -1
        return {"matches0": matches0, "covisibility_score": torch.full((b,), 0.75)}


def _fake_flexglue_matcher(**options):
    """A FlexGlueMatcher built through its constructor on the CPU, with the fake model."""
    from unittest.mock import patch

    options.setdefault("use_compile", False)
    with patch.object(ffg, "_import_flexglue", return_value=_FakeFlexGlue), \
         patch.object(ffg, "_flexglue_weights_path", return_value="/weights/flexglue.pth"):
        return ffg.FlexGlueMatcher(device="cpu", **options)


def _points(n, offset=0.0):
    return (np.stack([np.arange(n) * 10.0 + 5.0, np.arange(n) * 3.0 + 7.0], 1) + offset).astype(np.float32)


class FlexGlueMatcherLogicTest(unittest.TestCase):
    """FlexGlueMatcher without the network: options, preprocessing, coordinates, batching."""

    def setUp(self):
        rng = np.random.default_rng(2)
        self.img = rng.integers(0, 256, (376, 1241, 3), dtype=np.uint8)  # KITTI size
        self.img2 = rng.integers(0, 256, (376, 1241, 3), dtype=np.uint8)

    def test_constructor_forwards_the_options_to_flexglue(self):
        matcher = _fake_flexglue_matcher(n_layers=5, filter_threshold=0.2, max_distance_px=4.0, min_covisibility=0.3,
                                         mp="float16", feature_cache_size=3)
        self.assertEqual(matcher.matcher.args, dict(weights="/weights/flexglue.pth", n_layers=5, mp=None,  # CPU: fp32
                                                    describe=True, refine=False, filter_threshold=0.2,
                                                    max_distance_px=4.0, min_covisibility=0.3))
        self.assertEqual(matcher.feature_cache.capacity, 3)
        self.assertFalse(matcher.detector_free)
        with self.assertRaises(ValueError):
            _fake_flexglue_matcher(long_side=500)  # not a multiple of 32

    def test_factory_builds_it_from_preset_options(self):
        from unittest.mock import patch

        with patch.object(ffg, "_import_flexglue", return_value=_FakeFlexGlue), \
             patch.object(ffg, "_flexglue_weights_path", return_value="/weights/flexglue.pth"):
            matcher = fm.feature_matcher_factory(matcher_type=fm.FeatureMatcherTypes.FLEXGLUE, device="cpu",
                                                 n_layers=3, long_side=640, num_features=2000, use_compile=False)
        self.assertIsInstance(matcher, ffg.FlexGlueMatcher)
        self.assertEqual((matcher.matcher.args["n_layers"], matcher.long_side), (3, 640))
        self.assertEqual(matcher.matcher_type, fm.FeatureMatcherTypes.FLEXGLUE)

    def test_presets_build_a_descriptor_tracker_with_a_flexglue_matcher(self):
        from unittest.mock import MagicMock, patch

        from pyslam.local_features import feature_tracker as ft
        from pyslam.local_features.feature_tracker_configs import FeatureTrackerConfigs

        for name in ("FLEXGLUE_ALIKED", "FLEXGLUE_SUPERPOINT", "FLEXGLUE_ORB2"):
            with self.subTest(preset=name):
                preset = getattr(FeatureTrackerConfigs, name)
                self.assertEqual(preset["tracker_type"], ft.FeatureTrackerTypes.FLEXGLUE)
                with patch.object(ft, "feature_manager_factory", MagicMock()) as manager_factory, \
                     patch.object(ffg, "_import_flexglue", return_value=_FakeFlexGlue), \
                     patch.object(ffg, "_flexglue_weights_path", return_value="/weights/flexglue.pth"):
                    tracker = ft.feature_tracker_factory(**preset, device="cpu", use_compile=False)
                self.assertIs(type(tracker), ft.DescriptorFeatureTracker)
                self.assertIsInstance(tracker.matcher, ffg.FlexGlueMatcher)
                # the detector still provides keypoints and descriptors
                self.assertEqual(manager_factory.call_args.kwargs["descriptor_type"], preset["descriptor_type"])

    def test_images_are_resized_with_their_aspect_ratio_and_converted_to_rgb(self):
        matcher = _fake_flexglue_matcher()
        bgr = np.zeros((376, 1241, 3), np.uint8)
        bgr[..., 0] = 255  # blue in BGR
        features = matcher.describe(bgr)
        image, resize = matcher.matcher.described[-1]
        self.assertEqual(resize, (160, 512))
        self.assertEqual(tuple(features["features"].shape[-2:]), (20, 64))
        np.testing.assert_array_equal(image[0, :, 0, 0].numpy(), [0.0, 0.0, 1.0])  # RGB: blue last
        gray = np.full((480, 640), 128, np.uint8)
        matcher.describe(gray)
        self.assertEqual(tuple(matcher.matcher.described[-1][0].shape), (1, 3, 480, 640))
        rgb_matcher = _fake_flexglue_matcher(bgr_input=False)
        rgb_matcher.describe(bgr)
        np.testing.assert_array_equal(rgb_matcher.matcher.described[-1][0][0, :, 0, 0].numpy(), [1.0, 0.0, 0.0])

    def test_match_shifts_keypoints_reports_covisibility_and_reuses_features(self):
        matcher = _fake_flexglue_matcher()
        kps1, kps2 = cv2.KeyPoint.convert(_points(5)), cv2.KeyPoint.convert(_points(3, 0.25))
        des = np.zeros((5, 32), np.uint8)  # not read by FlexGlue
        result = matcher.match(self.img, self.img2, des, des[:3], kps1=kps1, kps2=kps2)
        k0, k1 = matcher.matcher.matched[-1]
        np.testing.assert_array_equal(k0[0].numpy(), _points(5) + 0.5)  # corner convention
        np.testing.assert_array_equal(k1[0].numpy(), _points(3, 0.25) + 0.5)
        np.testing.assert_array_equal(result.idxs1, [0, 1, 2])
        np.testing.assert_array_equal(result.idxs2, [0, 1, 2])
        self.assertEqual(result.idxs1.dtype, np.int32)
        self.assertEqual(matcher.last_covisibility_score, 0.75)
        matcher.match(self.img, self.img2, des, des[:3], kps1=kps1, kps2=kps2)
        self.assertEqual(len(matcher.matcher.described), 2)  # both images encoded once

    def test_empty_keypoints_skip_the_model(self):
        matcher = _fake_flexglue_matcher()
        des = np.zeros((5, 32), np.uint8)
        result = matcher.match(self.img, self.img2, des, des, kps1=cv2.KeyPoint.convert(_points(5)), kps2=[])
        self.assertEqual((len(result.idxs1), len(result.idxs2)), (0, 0))
        self.assertEqual(matcher.matcher.matched, [])

    def test_row_matching_drops_matches_off_the_epipolar_row(self):
        matcher = _fake_flexglue_matcher()
        pts1 = np.array([[100.0, 50.0], [200.0, 80.0], [300.0, 120.0]], np.float32)
        pts2 = np.array([[90.0, 50.0], [190.0, 140.0], [290.0, 120.5]], np.float32)  # second: other row
        des = np.zeros((3, 32), np.uint8)
        result = matcher.match(self.img, self.img2, des, des, kps1=cv2.KeyPoint.convert(pts1),
                               kps2=cv2.KeyPoint.convert(pts2), row_matching=True, max_disparity=50)
        self.assertEqual(sorted(result.idxs1.tolist()), [0, 2])

    def test_batched_matching_pads_chunks_and_falls_back_for_other_sizes(self):
        matcher = _fake_flexglue_matcher()
        small = np.zeros((240, 320, 3), np.uint8)  # other feature-map size: matched on its own
        others = [(self.img2, None, _points(3)), (self.img2, None, _points(5)), (self.img, None, []),
                  (small, None, _points(4)), (self.img2, None, _points(2))]
        results = matcher.match_frames_batch(self.img, None, _points(5), others, chunk=2)
        expected = [3, 5, 0, 4, 2]  # identity matches, never onto padding
        for (idxs1, idxs2), n in zip(results, expected):
            np.testing.assert_array_equal(idxs1, np.arange(n))
            np.testing.assert_array_equal(idxs2, np.arange(n))
        batch_sizes = [k0.shape[0] for k0, _ in matcher.matcher.matched]
        self.assertEqual(sorted(batch_sizes), [1, 1, 2])  # fallback pair + chunks of 2 and 1
        padded = [k1 for _, k1 in matcher.matcher.matched if k1.shape[0] == 2][0]
        self.assertTrue(np.all(padded[0, 3:].numpy() == ffg.kFlexGluePadOffset))  # far outside the image
        self.assertTrue(all(len(i1) == len(i2) == 0 for i1, i2 in matcher.match_frames_batch(self.img, None, [], others)))


class FlexGlueSlamIntegrationTest(unittest.TestCase):
    def test_frames_store_their_images_for_flexglue(self):
        from unittest.mock import MagicMock, patch

        from pyslam.slam import Frame
        from pyslam.slam.feature_tracker_shared import FeatureTrackerShared

        saved = {name: getattr(FeatureTrackerShared, name) for name in
                 ("feature_tracker", "feature_manager", "feature_matcher", "descriptor_distance",
                  "descriptor_distances", "oriented_features")}
        saved_store = Frame.is_store_imgs
        self.addCleanup(lambda: [setattr(FeatureTrackerShared, k, v) for k, v in saved.items()])
        self.addCleanup(setattr, Frame, "is_store_imgs", saved_store)
        tracker = MagicMock()
        tracker.matcher.matcher_type = fm.FeatureMatcherTypes.FLEXGLUE
        Frame.is_store_imgs = False
        with patch.object(FeatureTrackerShared, "init_cpp_module"):
            FeatureTrackerShared.set_feature_tracker(tracker, force=True)
        self.assertTrue(Frame.is_store_imgs)

    def test_compute_frame_matches_uses_the_matcher_batch_switch(self):
        from unittest.mock import MagicMock, patch

        from pyslam.slam import frame as frame_module
        from pyslam.slam.feature_tracker_shared import FeatureTrackerShared

        def fake_frame(n):
            kf = MagicMock()
            kf.is_bad.return_value = False
            kf.des, kf.kps, kf.img = np.zeros((n, 32), np.uint8), _points(n), np.zeros((8, 8, 3), np.uint8)
            return kf

        target, others = fake_frame(4), [fake_frame(3), fake_frame(2)]
        for batched in (True, False):
            with self.subTest(batched=batched):
                matcher = MagicMock(batched_frame_matching=batched, matcher_name="FlexGlueFeatureMatcher")
                matcher.match_frames_batch.return_value = [(np.arange(3), np.arange(3)), (np.arange(2), np.arange(2))]
                pair = MagicMock(idxs1=np.arange(1), idxs2=np.arange(1))
                matcher.match.return_value = pair
                with patch.object(FeatureTrackerShared, "feature_matcher", matcher), \
                     patch.object(frame_module, "_filter_keyframes_geometrically", side_effect=lambda t, kfs, **k: kfs):
                    out = frame_module.compute_frame_matches(target, others, {}, do_parallel=False)
                self.assertEqual(matcher.match_frames_batch.called, batched)
                self.assertEqual(matcher.match.call_count, 0 if batched else 2)
                self.assertEqual(len(out[(target, others[0])][0]), 3 if batched else 1)

    def test_parameters_defaults(self):
        from pyslam.config_parameters import Parameters

        if "PYSLAM_FLEXGLUE_BATCHED" not in os.environ:
            self.assertTrue(Parameters.kFlexGlueBatchedMatching)
        if "PYSLAM_FLEXGLUE_FEATURE_CACHE" not in os.environ:
            self.assertEqual(Parameters.kFlexGlueFeatureCacheSize, 64)

    def test_feature_matcher_imports_in_a_fresh_interpreter(self):
        # pyslam.config must set the native library paths before pyslam_utils is imported (the
        # model installer imports the matcher modules directly)
        import subprocess
        import sys

        code = "import pyslam.local_features.feature_matcher_flexglue, pyslam.local_features.feature_matcher"
        done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])


def _model_cached():
    import torch

    from pyslam.visual_models.weights import WeightsUnavailable, resolve_registered_weights

    owner_repo, sha = ffg.kFlexGlueRepo.split(":")
    snapshot = Path(torch.hub.get_dir()) / f"{owner_repo.replace('/', '_')}_{sha}"
    try:
        resolve_registered_weights(ffg.kFlexGlueWeights, offline=True)
    except WeightsUnavailable:
        return False
    return snapshot.is_dir()


@unittest.skipUnless(_model_cached(), "FlexGlue snapshot/weights not cached")
class FlexGlueModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("PYSLAM_OFFLINE", "1")  # never download from a test
        cls.matcher = fm.feature_matcher_factory(matcher_type=fm.FeatureMatcherTypes.FLEXGLUE, device="cpu",
                                                 n_layers=9)
        cls.img0 = cv2.imread(str(IMAGES / "kitti06-12-color.png"))
        cls.img1 = cv2.imread(str(IMAGES / "kitti06-13-color.png"))
        cls.img_right = cv2.imread(str(IMAGES / "kitti06-12-R-color.png"))
        orb = cv2.ORB_create(1000)
        cls.kps = {}
        for name in ("img0", "img1", "img_right"):
            img = getattr(cls, name)
            cls.kps[name] = orb.detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
        cls.des = np.zeros((1000, 32), np.uint8)  # descriptors are not read by FlexGlue

    def match(self, a, b):
        img_a, img_b = getattr(self, a), getattr(self, b)
        kps_a, kps_b = self.kps[a], self.kps[b]
        return self.matcher.match(img_a, img_b, self.des[: len(kps_a)], self.des[: len(kps_b)], kps1=kps_a,
                                  kps2=kps_b)

    def test_consecutive_frames_give_many_geometrically_consistent_matches(self):
        result = self.match("img0", "img1")
        self.assertGreater(len(result.idxs1), 150)
        self.assertEqual(len(set(result.idxs1.tolist())), len(result.idxs1))  # one-to-one
        self.assertEqual(len(set(result.idxs2.tolist())), len(result.idxs2))
        p0 = ffg.keypoints_to_array(self.kps["img0"])[result.idxs1]
        p1 = ffg.keypoints_to_array(self.kps["img1"])[result.idxs2]
        _, mask = cv2.findFundamentalMat(p0, p1, cv2.USAC_MAGSAC, 1.0, 0.999, 10000)
        self.assertGreater(mask.mean(), 0.8)
        self.assertGreater(self.matcher.last_covisibility_score, 0.5)

    def test_identical_images_match_every_keypoint_to_itself(self):
        result = self.match("img0", "img0")
        self.assertGreater(len(result.idxs1), 0.8 * len(self.kps["img0"]))
        np.testing.assert_array_equal(result.idxs1, result.idxs2)

    def test_features_are_cached_per_image(self):
        self.matcher.feature_cache.clear()
        self.match("img0", "img1")
        cached = self.matcher.feature_cache.get(self.img0)
        self.assertIsNotNone(cached)
        h, w = self.img0.shape[:2]
        self.assertEqual(tuple(cached["features"].shape[-2:]),
                         tuple(s // 8 for s in ffg.flexglue_resized_shape(h, w, self.matcher.long_side)))
        np.testing.assert_array_equal(cached["image_size"].cpu().numpy(), [[w, h]])  # (w, h): original size
        self.match("img0", "img_right")
        self.assertIs(self.matcher.feature_cache.get(self.img0), cached)  # reused, not recomputed

    def test_batched_frame_matching_equals_pairwise_matching(self):
        others = [(self.img1, None, self.kps["img1"]), (self.img_right, None, self.kps["img_right"]),
                  (self.img0, None, self.kps["img0"]), (self.img1, None, [])]
        batched = self.matcher.match_frames_batch(self.img0, None, self.kps["img0"], others, chunk=3)
        self.assertEqual(len(batched), len(others))
        for (img, _, kps), (idxs1, idxs2) in zip(others[:3], batched[:3]):
            serial = self.matcher.match(self.img0, img, self.des, self.des[: len(kps)], kps1=self.kps["img0"],
                                        kps2=kps)
            pairs_serial = set(zip(serial.idxs1.tolist(), serial.idxs2.tolist()))
            pairs_batched = set(zip(idxs1.tolist(), idxs2.tolist()))
            # equal up to floating-point ties at the confidence/distance thresholds
            self.assertGreater(len(pairs_serial & pairs_batched), 0.98 * max(len(pairs_serial), 1))
            self.assertLess(len(pairs_serial ^ pairs_batched), 0.02 * max(len(pairs_serial), 1) + 2)
        self.assertEqual(len(batched[3][0]), 0)

    def test_stereo_row_matching_keeps_rectified_matches_only(self):
        result = self.matcher.match(self.img0, self.img_right, self.des, self.des, kps1=self.kps["img0"],
                                    kps2=self.kps["img_right"], row_matching=True, max_disparity=200)
        p0 = ffg.keypoints_to_array(self.kps["img0"])[result.idxs1]
        p1 = ffg.keypoints_to_array(self.kps["img_right"])[result.idxs2]
        self.assertGreater(len(p0), 100)
        from pyslam.config_parameters import Parameters

        self.assertTrue(np.all(np.abs(p0[:, 1] - p1[:, 1]) < Parameters.kStereoMatchingMaxRowDistance))
        self.assertTrue(np.all(np.abs(p0[:, 0] - p1[:, 0]) < 200))
        self.assertGreater(np.mean(p0[:, 0] - p1[:, 0] >= 0), 0.95)  # left-right: positive disparity


if __name__ == "__main__":
    unittest.main()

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

"""Regression tests for global bundle adjustment (GBA) after loop closure.

Bug: GBA reused the local-BA schedule (robust rounds, outlier removal, non-robust rounds). Right
after a loop correction many observations are still inconsistent, so removing them could leave a
keyframe with a handful of edges, and the non-robust rounds then moved it to an arbitrary pose:
isolated misplaced keyframes and kinks in the trajectory after a loop closure.

Covered here:
- GBA keeps the robust kernel and still converges with many outlier observations;
- a keyframe with fewer than kGBAMinKeyframeInlierObservations inliers gets no update;
- correct_after_GBA() carries such a keyframe with its spanning-tree parent.
"""

import sys
import unittest
from unittest import TestCase

import numpy as np

import pyslam.config as config
from pyslam.config_parameters import Parameters

USE_CPP = True
Parameters.USE_CPP_CORE = USE_CPP
Parameters.kGBADebugAndPrintToFile = False  # do not overwrite logs/gba.log of real runs

from pyslam.slam.cpp import CPP_AVAILABLE, cpp_module, python_module
from pyslam.slam.feature_tracker_shared import FeatureTrackerShared
from pyslam.local_features.feature_tracker import feature_tracker_factory
from pyslam.local_features.feature_tracker_configs import FeatureTrackerConfigs
from pyslam.utilities.geometry import poseRt

from test_slam_cpp_search_by_sim3 import _make_camera, _project


kNumPoints = 150
kNumKeyframes = 6
kWeakKeyframeIndex = 3  # this keyframe observes only kNumWeakObservations points
kNumWeakObservations = 5
kOutlierKeyframeIndex = 4  # this keyframe gets kOutlierRatio of its observations corrupted
kOutlierRatio = 0.3


def _setup_feature_tracker():
    tracker_config = FeatureTrackerConfigs.ORB2.copy()
    tracker_config["num_features"] = 200
    feature_tracker = feature_tracker_factory(**tracker_config)
    FeatureTrackerShared.set_feature_tracker(feature_tracker, force=True)


def _gt_Tcw(i):
    # cameras translate along x, looking along +z
    return poseRt(np.eye(3), np.array([-0.25 * i, 0.0, 0.0]))


def _build_scene(module, rng, with_outliers=False, outlier_rng=None):
    """Keyframes observing a common set of map points, with noisy initial poses and points.
    Outliers are drawn from outlier_rng so that the scene is otherwise the same with or without."""
    camera = _make_camera(module)
    K = camera.K
    pts_w = np.column_stack(
        [
            rng.uniform(-1.5, 2.5, kNumPoints),
            rng.uniform(-1.0, 1.0, kNumPoints),
            rng.uniform(4.0, 8.0, kNumPoints),
        ]
    )
    color = np.array([255, 0, 0], dtype=np.uint8)
    points = [module.MapPoint(pts_w[i], color) for i in range(kNumPoints)]
    map_obj = module.Map()

    keyframes = []
    for k in range(kNumKeyframes):
        point_idxs = (
            np.arange(kNumWeakObservations) if k == kWeakKeyframeIndex else np.arange(kNumPoints)
        )
        Tcw = _gt_Tcw(k)
        pts_c = pts_w[point_idxs] @ Tcw[:3, :3].T + Tcw[:3, 3]
        kps = _project(K, pts_c).astype(np.float32)
        if with_outliers and k == kOutlierKeyframeIndex:
            num_outliers = int(kOutlierRatio * len(kps))
            # wrong associations: random direction, large magnitude
            angles = outlier_rng.uniform(0, 2 * np.pi, num_outliers)
            radii = outlier_rng.uniform(50, 150, num_outliers)
            offsets = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
            kps[:num_outliers] += offsets.astype(np.float32)
        n = len(point_idxs)

        Tcw_noisy = Tcw.copy()
        if k > 0:
            Tcw_noisy[:3, 3] += rng.normal(0, 0.02, 3)
        frame = module.Frame(camera=camera, img=None)
        frame.update_pose(Tcw_noisy)
        frame.kps = kps.copy()
        frame.kpsu = kps.copy()
        frame.octaves = np.zeros(n, dtype=np.int32)
        frame.des = np.zeros((n, 32), dtype=np.uint8)
        frame.outliers = np.zeros(n, dtype=bool)
        frame.points = np.array([points[i] for i in point_idxs], dtype=object)
        kf = module.KeyFrame(frame=frame)
        map_obj.add_keyframe(kf)  # assigns kid (kid 0 is fixed in BA)
        for idx, i in enumerate(point_idxs):
            points[i].add_observation(kf, idx)
        keyframes.append(kf)

    for p in points:
        p.update_position(np.asarray(p.pt()).reshape(3) + rng.normal(0, 0.01, 3))
    return map_obj, keyframes, points


def _run_gba(module, keyframes, points):
    result_dict = {}
    mse, result_dict = module.optimizer_g2o.global_bundle_adjustment(
        keyframes=keyframes,
        points=points,
        rounds=10,
        loop_kf_id=1,
        use_robust_kernel=True,
        result_dict=result_dict,
        verbose=False,
    )
    return mse, result_dict


class _GBATestsMixin:
    module = None

    def _check_weak_keyframe_not_updated(self):
        rng = np.random.RandomState(0)
        _, keyframes, points = _build_scene(self.module, rng)
        mse, result = _run_gba(self.module, keyframes, points)
        self.assertGreaterEqual(mse, 0.0)
        updates = result["keyframe_updates"]
        weak = keyframes[kWeakKeyframeIndex]
        self.assertNotIn(
            weak.id,
            updates,
            "an under-constrained keyframe must not get a GBA update (it follows its parent)",
        )
        self.assertEqual(result["num_untrusted_keyframes"], 1)
        for k, kf in enumerate(keyframes):
            if k == kWeakKeyframeIndex:
                continue
            self.assertIn(kf.id, updates)

    def _check_robust_gba_with_outliers(self):
        # Monocular GBA fixes only keyframe 0, so the scale is free: compare with the same scene
        # solved without outliers rather than with the ground truth.
        _, keyframes_ref, points_ref = _build_scene(self.module, np.random.RandomState(1))
        _, result_ref = _run_gba(self.module, keyframes_ref, points_ref)
        _, keyframes, points = _build_scene(
            self.module,
            np.random.RandomState(1),
            with_outliers=True,
            outlier_rng=np.random.RandomState(2),
        )
        _, result = _run_gba(self.module, keyframes, points)
        updates = result["keyframe_updates"]
        updates_ref = result_ref["keyframe_updates"]
        baseline = np.linalg.norm(_gt_Tcw(1)[:3, 3] - _gt_Tcw(0)[:3, 3])
        for k, kf in enumerate(keyframes):
            if k == kWeakKeyframeIndex:
                continue
            self.assertIn(kf.id, updates)
            Twc = np.linalg.inv(np.asarray(updates[kf.id]))
            Twc_ref = np.linalg.inv(np.asarray(updates_ref[keyframes_ref[k].id]))
            err = np.linalg.norm(Twc[:3, 3] - Twc_ref[:3, 3])
            print(f"keyframe {k}: GBA position difference with/without outliers {err:.4f}")
            self.assertLess(
                err,
                0.05 * baseline,
                f"keyframe {k}: GBA position moved by {err:.4f} because of outlier observations",
            )


@unittest.skipUnless(CPP_AVAILABLE, "C++ core is not available")
class TestGlobalBundleAdjustmentCpp(TestCase, _GBATestsMixin):
    module = cpp_module

    @classmethod
    def setUpClass(cls):
        _setup_feature_tracker()

    def test_weak_keyframe_not_updated(self):
        self._check_weak_keyframe_not_updated()

    def test_robust_gba_with_outliers(self):
        self._check_robust_gba_with_outliers()


class TestGlobalBundleAdjustmentPython(TestCase, _GBATestsMixin):
    module = python_module

    @classmethod
    def setUpClass(cls):
        _setup_feature_tracker()

    def test_weak_keyframe_not_updated(self):
        self._check_weak_keyframe_not_updated()

    def test_robust_gba_with_outliers(self):
        self._check_robust_gba_with_outliers()


class _LocalMappingStub:
    def request_stop(self):
        pass

    def wait_stopped(self, timeout=None):
        return True

    def release(self):
        pass


class _SlamStub:
    def __init__(self, map_obj):
        self.map = map_obj
        self.local_mapping = _LocalMappingStub()


@unittest.skipUnless(CPP_AVAILABLE, "C++ core is not available")
class TestCorrectAfterGBA(TestCase):
    """A keyframe without GBA update must be carried rigidly by its spanning-tree parent."""

    def test_keyframe_without_update_follows_parent(self):
        from pyslam.slam.global_bundle_adjustment import GlobalBundleAdjustment

        module = cpp_module
        camera = _make_camera(module)
        map_obj = module.Map()
        keyframes = []
        for k in range(3):
            frame = module.Frame(camera=camera, img=None)
            a = 0.1 * k  # some yaw, so that the relative poses are not pure translations
            Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            Tcw = _gt_Tcw(k)
            Tcw[:3, :3] = Ry
            frame.update_pose(Tcw)
            kf = module.KeyFrame(frame=frame)
            map_obj.add_keyframe(kf)
            if keyframes:
                kf.set_parent(keyframes[-1])
            keyframes.append(kf)
        origins = set(map_obj.keyframe_origins)
        origins.add(keyframes[0])
        map_obj.keyframe_origins = origins

        kf0, kf1, kf2 = keyframes
        T12_before = np.asarray(kf1.Tcw()) @ np.asarray(kf2.Twc())  # pose of kf2 in kf1

        # GBA moved kf1 by 1 m along x (in the world), kf2 got no update (untrusted)
        T1wc_new = np.asarray(kf1.Twc()).copy()
        T1wc_new[:3, 3] += np.array([1.0, 0.0, 0.0])
        loop_kf_id = 1
        gba = GlobalBundleAdjustment(_SlamStub(map_obj), use_multiprocessing=False)
        gba.loop_kf_id = loop_kf_id
        gba.result_dict_queue.append(
            {
                "keyframe_updates": {
                    kf0.id: np.asarray(kf0.Tcw()).copy(),
                    kf1.id: np.linalg.inv(T1wc_new),
                },
                "point_updates": {},
                "num_untrusted_keyframes": 1,
            }
        )
        self.assertTrue(gba.correct_after_GBA())

        np.testing.assert_allclose(np.asarray(kf1.Twc()), T1wc_new, atol=1e-9)
        T12_after = np.asarray(kf1.Tcw()) @ np.asarray(kf2.Twc())
        np.testing.assert_allclose(T12_after, T12_before, atol=1e-9)


if __name__ == "__main__":
    unittest.main()

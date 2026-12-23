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

"""Tests for the orientations of the ScanNet ground truth."""

import os
import tempfile
import unittest
from unittest import TestCase

import numpy as np
from scipy.spatial.transform import Rotation

from pyslam.io.ground_truth import groundtruth_factory


def make_poses(num):
    poses = np.tile(np.eye(4), (num, 1, 1))
    poses[:, :3, :3] = Rotation.random(num, random_state=0).as_matrix()
    poses[:, :3, 3] = np.arange(3 * num).reshape(num, 3)
    return poses


def load(poses):
    with tempfile.TemporaryDirectory() as path:
        pose_dir = os.path.join(path, "scans", "scene", "pose")
        os.makedirs(pose_dir)
        for i, pose in enumerate(poses):
            np.savetxt(os.path.join(pose_dir, f"{i}.txt"), pose)
        return groundtruth_factory({"type": "scannet", "base_path": path, "name": "scene"})


class TestScannetGroundTruth(TestCase):
    def test_poses_match_pose_files(self):
        poses = make_poses(6)
        _, loaded, _ = load(poses).getFull6dTrajectory()
        np.testing.assert_allclose(loaded, poses[1:-1], atol=1e-8)

    def test_lost_tracking_frame(self):
        poses = make_poses(3)
        poses[1] = -np.inf
        sample = load(poses).getTimestampPoseAndAbsoluteScale(1)
        self.assertTrue(np.isnan(sample[4:8]).all())


if __name__ == "__main__":
    unittest.main()

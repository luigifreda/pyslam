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
* Ground-truth poses interpolated by find_poses_associations().
"""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

import pyslam.config  # noqa: F401  Configure paths for the compiled dependencies.

from pyslam.utilities.geom_trajectory import find_poses_associations
from pyslam.utilities.geometry import poseRt


def test_rotation_interpolation_matches_slerp():
    # the two rotations do not commute
    R0 = Rotation.from_euler("z", 90, degrees=True)
    R1 = R0 * Rotation.from_euler("x", 10, degrees=True)
    gt_timestamps = np.array([0.0, 0.1])
    gt_poses = np.array(
        [poseRt(R0.as_matrix(), np.zeros(3)), poseRt(R1.as_matrix(), np.array([1.0, 0.0, 0.0]))]
    )
    timestamps = np.array([0.025, 0.05, 0.075])
    est_poses = np.array([np.eye(4)] * len(timestamps))

    _, _, assoc_gt_poses = find_poses_associations(
        timestamps, est_poses, gt_timestamps, gt_poses, verbose=False
    )

    assert len(assoc_gt_poses) == len(timestamps)
    expected = Slerp(gt_timestamps, Rotation.concatenate([R0, R1]))(timestamps).as_matrix()
    for T, R_expected, t in zip(assoc_gt_poses, expected, timestamps):
        np.testing.assert_allclose(T[:3, :3], R_expected, atol=1e-9)
        np.testing.assert_allclose(T[:3, 3], [t / 0.1, 0.0, 0.0], atol=1e-12)

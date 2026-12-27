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
* Ground-truth poses and positions interpolated by the trajectory associations.
"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation, Slerp

import pyslam.config  # noqa: F401  Configure paths for the compiled dependencies.

import trajectory_tools

from pyslam.utilities.geom_trajectory import (
    align_trajectories_with_svd,
    find_poses_associations,
    find_trajectories_associations,
    find_trajectories_associations_cpp,
)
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


# Ground truth with lost tracking at samples 4 and 5, as in ScanNet (-inf matrices).
LOST = [4, 5]


def make_lost_tracking_gt(num=12):
    timestamps = np.arange(num) / 30.0
    rotvecs = np.outer(np.radians(5.0 * np.arange(num)), [0.0, 0.0, 1.0])
    rotations = Rotation.from_rotvec(rotvecs).as_matrix()
    a = 0.3 * np.arange(num)
    positions = np.stack([np.cos(a), np.sin(a), 0.1 * a**2], axis=1)
    poses = np.array([poseRt(R, t) for R, t in zip(rotations, positions)])
    lost_poses = poses.copy()
    lost_poses[LOST, :3, :3] = np.nan
    lost_poses[LOST, :3, 3] = -np.inf
    return timestamps, poses, lost_poses


def test_poses_at_gt_timestamps_skip_only_the_lost_samples():
    timestamps, poses, lost_poses = make_lost_tracking_gt()
    ids = np.arange(len(timestamps))
    _, assoc_ids, assoc_gt = find_poses_associations(
        timestamps, ids, timestamps, lost_poses, verbose=False
    )
    # sample 3 is kept: it coincides with a valid gt pose and does not need the lost sample 4.
    # The last sample has no gt interval.
    assert assoc_ids.tolist() == [0, 1, 2, 3, 6, 7, 8, 9, 10]
    np.testing.assert_allclose(assoc_gt, poses[assoc_ids], atol=1e-9)


def test_poses_between_gt_timestamps_skip_intervals_with_a_lost_end():
    timestamps, _, lost_poses = make_lost_tracking_gt()
    ids = np.arange(len(timestamps) - 1)
    _, assoc_ids, assoc_gt = find_poses_associations(
        timestamps[:-1] + 0.01, ids, timestamps, lost_poses, verbose=False
    )
    assert assoc_ids.tolist() == [0, 1, 2, 6, 7, 8, 9, 10]
    assert np.isfinite(assoc_gt).all()


def test_poses_all_lost():
    timestamps, _, lost_poses = make_lost_tracking_gt()
    lost_poses[:] = np.nan
    result = find_poses_associations(timestamps, lost_poses, timestamps, lost_poses, verbose=False)
    assert [len(r) for r in result] == [0, 0, 0]


@pytest.mark.parametrize(
    "associate", [find_trajectories_associations, find_trajectories_associations_cpp]
)
@pytest.mark.parametrize(
    "offset, expected",
    [(0.0, [0, 1, 2, 3, 6, 7, 8, 9, 10]), (0.01, [0, 1, 2, 6, 7, 8, 9, 10])],
)
def test_positions_skip_lost_samples(associate, offset, expected):
    timestamps, poses, lost_poses = make_lost_tracking_gt()
    positions = np.ascontiguousarray(poses[:, :3, 3])
    lost_positions = np.ascontiguousarray(lost_poses[:, :3, 3])
    assoc_ts, assoc_est, assoc_gt = associate(
        timestamps + offset, positions, timestamps, lost_positions, verbose=False
    )
    np.testing.assert_array_equal(assoc_ts, timestamps[expected] + offset)
    np.testing.assert_array_equal(assoc_est, positions[expected])
    ratio = offset * 30.0
    next_ids = np.array(expected) + 1
    np.testing.assert_allclose(
        assoc_gt, (1 - ratio) * positions[expected] + ratio * positions[next_ids], atol=1e-9
    )


def test_alignment_with_lost_samples():
    timestamps, poses, lost_poses = make_lost_tracking_gt()
    est = np.ascontiguousarray(poses[:, :3, 3])
    lost_positions = np.ascontiguousarray(lost_poses[:, :3, 3])
    T_gt_est, rms_error, _ = align_trajectories_with_svd(
        timestamps, est, timestamps, lost_positions, find_scale=True
    )
    assert 0 <= rms_error < 1e-9
    np.testing.assert_allclose(T_gt_est, np.eye(4), atol=1e-9)


def test_incremental_aligners_with_lost_samples():
    timestamps, poses, lost_poses = make_lost_tracking_gt()
    est = list(poses[:, :3, 3])
    lost_positions = list(lost_poses[:, :3, 3])

    aligner = trajectory_tools.IncrementalTrajectoryAligner(timestamps.tolist(), lost_positions)
    assert aligner.update_trajectory(timestamps.tolist(), est) == 9
    no_lba = trajectory_tools.IncrementalTrajectoryAlignerNoLBA(timestamps.tolist(), lost_positions)
    added = [no_lba.add_estimate(t, p) for t, p in zip(timestamps, est)]
    assert np.flatnonzero(added).tolist() == [0, 1, 2, 3, 6, 7, 8, 9, 10]

    for result in (aligner.result(), no_lba.result()):
        assert result.valid
        assert result.n_pairs == 9
        np.testing.assert_allclose(result.T_gt_est, np.eye(4), atol=1e-9)

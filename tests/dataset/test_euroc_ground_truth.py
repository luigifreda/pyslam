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
* The EuRoC ground truth is the body (IMU) pose: EurocGroundTruth must return the cam0 pose.
"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pyslam.io.ground_truth import EurocGroundTruth

# cam0 T_BS of the EuRoC MH sequences (mav0/cam0/sensor.yaml)
kT_BS = np.array(
    [
        [0.0148655429818, -0.999880929698, 0.00414029679422, -0.0216401454975],
        [0.999557249008, 0.0149672133247, 0.025715529948, -0.064676986768],
        [-0.0257744366974, 0.00375618835797, 0.999660727178, 0.00981073058949],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


def body_poses(num):
    poses = np.repeat(np.eye(4)[None], num, axis=0)
    for i in range(num):
        poses[i, :3, :3] = Rotation.from_euler("xyz", [0.1 * i, -0.2 + 0.05 * i, 0.3 * i]).as_matrix()
        poses[i, :3, 3] = [1.0 + 0.1 * i, -2.0 + 0.05 * i, 0.5 - 0.02 * i]
    return poses


def write_sequence(root, poses, timestamps_ns):
    mav0 = root / "MH01" / "mav0"
    (mav0 / "state_groundtruth_estimate0").mkdir(parents=True)
    (mav0 / "cam0").mkdir(parents=True)
    values = ", ".join(repr(float(v)) for v in kT_BS.ravel())
    (mav0 / "cam0" / "sensor.yaml").write_text(
        "# General sensor definitions.\nsensor_type: camera\n"
        f"T_BS:\n  cols: 4\n  rows: 4\n  data: [{values}]\n"
    )
    with (mav0 / "state_groundtruth_estimate0" / "data.csv").open("w") as f:
        f.write("#timestamp, p_RS_R_x [m], p_RS_R_y [m], p_RS_R_z [m], q_RS_w [], q_RS_x [], q_RS_y [], q_RS_z []\n")
        for t, pose in zip(timestamps_ns, poses):
            qx, qy, qz, qw = Rotation.from_matrix(pose[:3, :3]).as_quat()
            x, y, z = pose[:3, 3]
            f.write(",".join([str(t)] + [repr(float(v)) for v in (x, y, z, qw, qx, qy, qz)]) + "\n")
    with (mav0 / "cam0" / "data.csv").open("w") as f:
        f.write("#timestamp [ns],filename\n")
        for t in timestamps_ns:
            f.write(f"{t},{t}.png\n")


@pytest.mark.parametrize("convert", [True, False])
def test_euroc_groundtruth_is_in_the_camera_frame(tmp_path, monkeypatch, convert):
    num = 6
    poses_wb = body_poses(num)
    timestamps_ns = [1403636580000000000 + 50_000_000 * i for i in range(num)]
    write_sequence(tmp_path, poses_wb, timestamps_ns)
    monkeypatch.setattr(EurocGroundTruth, "kConvertToCameraFrame", convert)

    gt = EurocGroundTruth(str(tmp_path), "MH01")
    _, poses, timestamps = gt.getFull6dTrajectory()

    # getFull6dTrajectory() skips the first and the last sample
    expected = poses_wb[1 : num - 1] @ (kT_BS if convert else np.eye(4))
    assert len(poses) == len(expected)
    np.testing.assert_allclose(timestamps, np.array(timestamps_ns[1 : num - 1]) * 1e-9)
    np.testing.assert_allclose(poses, expected, atol=1e-9)
    _, x, y, z, _ = gt.getTimestampPositionAndAbsoluteScale(2)
    np.testing.assert_allclose([x, y, z], (poses_wb[2] @ (kT_BS if convert else np.eye(4)))[:3, 3])

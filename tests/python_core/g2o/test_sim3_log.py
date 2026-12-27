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
* The Sim(3) logarithm and exponential of g2o, which define the error of the essential graph edges.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.linalg import logm

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pyslam.config  # noqa: F401  (sets up the import paths)
import g2o


def rotation(axis_angle):
    angle = np.linalg.norm(axis_angle)
    x, y, z = axis_angle / angle if angle > 0 else np.zeros(3)
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


class TestSim3Log(unittest.TestCase):
    """g2o missed a "-1" in the small-rotation branch: with a scale other than 1 the log lost the
    translation orthogonal to the rotation axis, so the essential graph could tear keyframes of a
    straight path tens of meters apart at almost no cost."""

    AXIS = np.array([0.6, 0.64, 0.48])
    TRANSLATION = np.array([1.5, -0.7, 3.0])

    def cases(self):
        for angle in (0.0, 1e-4, 1e-3, 4e-3, 5e-3, 2e-2, 0.5):  # the branch changes at ~4.5e-3 rad
            for sigma in (0.0, 1e-6, 1e-4, -1e-4, 3e-3, -3e-3, 5e-2, 0.9):
                with self.subTest(angle=angle, sigma=sigma):
                    R, s = rotation(angle * self.AXIS), np.exp(sigma)
                    yield R, s, g2o.Sim3(R, self.TRANSLATION, s)

    def test_log_matches_the_matrix_logarithm(self):
        for R, s, sim3 in self.cases():
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = s * R, self.TRANSLATION
            expected = np.real(logm(M))[:3, 3]
            np.testing.assert_allclose(np.ravel(sim3.log())[3:6], expected, atol=1e-3)

    def test_exp_inverts_log(self):
        for R, s, sim3 in self.cases():
            back = g2o.Sim3(np.ravel(sim3.log()))
            np.testing.assert_allclose(np.ravel(back.translation()), self.TRANSLATION, atol=1e-3)
            np.testing.assert_allclose(back.rotation().matrix(), R, atol=1e-4)
            self.assertAlmostEqual(back.scale(), s, places=9)


if __name__ == "__main__":
    unittest.main()

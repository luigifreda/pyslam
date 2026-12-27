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
* Loop connections for the essential graph: only new links to the other side of the loop.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pyslam.config  # noqa: F401  (sets up the import paths)
from pyslam.loop_closing.loop_closing import compute_loop_connections, compute_loop_side_keyframes


class FakeKeyFrame:
    """Covisibility before fusion (covisible) and after update_connections() (connected)."""

    def __init__(self, kid):
        self.kid = kid
        self.covisible = set()
        self.after_fusion = set()
        self.updated = False

    def get_covisible_keyframes(self):
        return list(self.connected() if self.updated else self.covisible)

    def update_connections(self):
        self.updated = True

    def get_connected_keyframes(self):
        return list(self.connected())

    def connected(self):
        return self.after_fusion if self.updated else self.covisible

    def __repr__(self):
        return f"KF{self.kid}"


def link(a, b, after_fusion_only=False):
    if not after_fusion_only:
        a.covisible.add(b)
        b.covisible.add(a)
    a.after_fusion.add(b)
    b.after_fusion.add(a)


def kids(keyframes):
    return sorted(kf.kid for kf in keyframes)


class TestLoopConnections(unittest.TestCase):
    def setUp(self):
        # Loop side 0..9; this side 50..64. The corrected group (covisible set of the current
        # keyframe 64) is 50 and 58..64: it skips 51..57, which stay uncorrected.
        self.kf = {k: FakeKeyFrame(k) for k in list(range(10)) + list(range(50, 65))}
        for a in range(50, 64):
            link(self.kf[a], self.kf[a + 1])  # consecutive keyframes are covisible
        for a in range(58, 64):
            link(self.kf[a], self.kf[64])
        link(self.kf[50], self.kf[64])
        for a in range(9):
            link(self.kf[a], self.kf[a + 1])
        self.current = self.kf[64]
        self.loop_kf = self.kf[3]
        self.group = [self.kf[50]] + [self.kf[k] for k in range(58, 65)]
        # taken before the correction updates any connection
        self.loop_side = compute_loop_side_keyframes(self.loop_kf)

    def connections(self):
        return compute_loop_connections(self.group, self.current, self.loop_kf, self.loop_side)

    def test_loop_side_is_the_loop_keyframe_group_and_its_neighbors(self):
        self.assertEqual(kids(self.loop_side), [1, 2, 3, 4, 5])

    def test_skipped_keyframes_of_this_side_are_not_loop_connections(self):
        # Fusion links group keyframes to the loop side and to the skipped 51..57 (this side)
        for k in (62, 63, 64):
            for j in (2, 3, 4):
                link(self.kf[k], self.kf[j], after_fusion_only=True)
        link(self.kf[63], self.kf[55], after_fusion_only=True)
        link(self.kf[64], self.kf[53], after_fusion_only=True)
        link(self.kf[64], self.kf[56], after_fusion_only=True)

        connections = self.connections()

        for kfi, connected in connections.items():
            self.assertTrue(
                all(c.kid < 10 for c in connected),
                f"{kfi}: loop connections to this side of the loop: {kids(connected)}",
            )
        self.assertEqual(kids(connections[self.kf[64]]), [2, 3, 4])
        self.assertEqual(kids(connections[self.kf[63]]), [2, 3, 4])
        self.assertEqual(connections[self.kf[58]], [])

    def test_links_outside_the_loop_side_are_not_loop_connections(self):
        # 8 is on the old side but outside the loop keyframe's neighborhood: not a loop connection
        link(self.kf[64], self.kf[8], after_fusion_only=True)
        link(self.kf[64], self.kf[3], after_fusion_only=True)
        connections = self.connections()
        self.assertEqual(kids(connections[self.kf[64]]), [3])

    def test_group_members_are_never_loop_connections(self):
        link(self.kf[50], self.kf[61], after_fusion_only=True)  # new link inside the group
        connections = self.connections()
        self.assertNotIn(self.kf[61], connections[self.kf[50]])

    def test_verified_loop_pair_is_always_kept(self):
        # No new link to the loop keyframe after fusion: the verified pair is still a connection
        connections = self.connections()
        self.assertIn(self.loop_kf, connections[self.current])
        self.assertTrue(all(isinstance(v, list) for v in connections.values()))


if __name__ == "__main__":
    unittest.main()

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
from pyslam.loop_closing.loop_closing import compute_loop_connections, is_on_loop_side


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
        # Loop side 0..19; this side 50..64. Consecutive keyframes are covisible up to 3 apart.
        # The corrected group (covisible set of the current keyframe 64) is 50 and 58..64: it
        # skips 51..57, which stay uncorrected.
        self.kf = {k: FakeKeyFrame(k) for k in list(range(20)) + list(range(50, 65))}
        for side in (range(0, 20), range(50, 65)):
            for a in side:
                for d in (1, 2, 3):
                    if a + d in side:
                        link(self.kf[a], self.kf[a + d])
        for a in range(58, 64):
            link(self.kf[a], self.kf[64])
        link(self.kf[50], self.kf[64])
        self.current = self.kf[64]
        self.loop_kf = self.kf[5]
        self.group = [self.kf[50]] + [self.kf[k] for k in range(58, 65)]

    def connections(self):
        return compute_loop_connections(self.group, self.current, self.loop_kf)

    def test_skipped_keyframes_of_this_side_are_not_loop_connections(self):
        # Fusion links group keyframes to the loop side and to the skipped 51..57 (this side,
        # previous neighbors of 50 or 58..60)
        for k in (62, 63, 64):
            for j in (4, 5, 6):
                link(self.kf[k], self.kf[j], after_fusion_only=True)
        link(self.kf[63], self.kf[55], after_fusion_only=True)
        link(self.kf[64], self.kf[53], after_fusion_only=True)
        link(self.kf[64], self.kf[56], after_fusion_only=True)

        connections = self.connections()

        for kfi, connected in connections.items():
            self.assertTrue(
                all(c.kid < 20 for c in connected),
                f"{kfi}: loop connections to this side of the loop: {kids(connected)}",
            )
        self.assertEqual(kids(connections[self.kf[64]]), [4, 5, 6])
        self.assertEqual(kids(connections[self.kf[63]]), [4, 5, 6])
        self.assertEqual(connections[self.kf[58]], [])

    def test_repeated_loop_keeps_the_links_to_the_loop_side(self):
        # A previous loop correction already made the group covisible with the loop side (as in
        # direct SLAM, which closes a loop every few keyframes along a revisited stretch).
        for k in (58, 59):
            for j in (3, 4, 5):
                link(self.kf[k], self.kf[j])
        for j in (2, 3, 4, 6, 15):
            link(self.kf[64], self.kf[j], after_fusion_only=True)
        self.assertEqual(kids(self.connections()[self.kf[64]]), [2, 3, 4, 5, 6, 15])

    def test_repeated_loop_still_rejects_skipped_keyframes_of_this_side(self):
        for j in (3, 4, 5):
            link(self.kf[58], self.kf[j])
        link(self.kf[64], self.kf[55], after_fusion_only=True)
        self.assertEqual(kids(self.connections()[self.kf[64]]), [5])

    def test_side_of_the_loop(self):
        side = [k for k, kf in self.kf.items() if is_on_loop_side(kf, self.current, self.loop_kf)]
        self.assertEqual(side, list(range(20)))

    def test_old_keyframes_beyond_the_loop_side_stay_loop_connections(self):
        # As in ORB-SLAM2: a new link to a keyframe no group keyframe saw is a loop connection
        link(self.kf[64], self.kf[15], after_fusion_only=True)
        link(self.kf[64], self.kf[5], after_fusion_only=True)
        self.assertEqual(kids(self.connections()[self.kf[64]]), [5, 15])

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

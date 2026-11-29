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
* GlobalBundleAdjustment.stop() / start() with a worker that does not exit in time:
* - a process that ignores SIGTERM is joined after terminate() and then killed;
* - a thread (no terminate()) does not crash stop(), and start() refuses to launch a new GBA
*   while the old worker still runs, since that would reset the abort flag under it.
"""

import queue
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pyslam.config import Config  # Configure the compiled dependency paths.
from pyslam.slam.global_bundle_adjustment import GlobalBundleAdjustment


class StuckThread:
    """A thread-like worker that never exits; threads have no terminate()."""

    def __init__(self):
        self.joins = 0

    def is_alive(self):
        return True

    def join(self, timeout=None):
        self.joins += 1


class StubbornProcess:
    """A process-like worker that ignores SIGTERM and dies on SIGKILL."""

    def __init__(self):
        self.calls = []
        self.alive = True

    def is_alive(self):
        return self.alive

    def join(self, timeout=None):
        self.calls.append("join")

    def terminate(self):
        self.calls.append("terminate")

    def kill(self):
        self.calls.append("kill")
        self.alive = False


def make_gba():
    slam = SimpleNamespace(map=Mock(), local_mapping=Mock())
    return GlobalBundleAdjustment(slam, use_multiprocessing=False)


class TestGbaStopRestart(unittest.TestCase):
    def test_stuck_thread_does_not_crash_stop_and_blocks_restart(self):
        gba = make_gba()
        worker = StuckThread()
        gba.process = worker
        gba._is_running.value = 1
        gba.stop()  # used to call Thread.terminate(), which does not exist
        self.assertEqual(gba._is_running.value, 0)
        self.assertTrue(gba.opt_abort_flag.value)
        with patch("pyslam.slam.global_bundle_adjustment.threading.Thread") as thread_cls:
            gba.start(loop_kf_id=3)
            thread_cls.assert_not_called()
        self.assertIs(gba.process, worker)
        self.assertTrue(gba.opt_abort_flag.value, "start() reset the abort flag of a running worker")
        gba.map.get_keyframes.assert_not_called()

    def test_restart_after_the_worker_exited(self):
        gba = make_gba()
        gba.process = SimpleNamespace(is_alive=lambda: False, join=lambda timeout=None: None)
        gba.map.get_keyframes.return_value = []
        gba.map.get_points.return_value = []
        with patch("pyslam.slam.global_bundle_adjustment.threading.Thread") as thread_cls:
            gba.start(loop_kf_id=3)
            thread_cls.assert_called_once()
            thread_cls.return_value.start.assert_called_once()
        self.assertFalse(gba.opt_abort_flag.value)

    def test_process_ignoring_sigterm_is_joined_then_killed(self):
        gba = make_gba()
        # Exercise the multiprocessing branch without a real child process.
        gba.use_multiprocessing = True
        gba.mp_opt_abort_flag = SimpleNamespace(value=False)
        gba.q_message = queue.Queue()
        gba.q_message.put("Finished")
        worker = StubbornProcess()
        gba.process = worker
        gba._is_running.value = 1
        gba.stop()
        self.assertEqual(worker.calls, ["join", "terminate", "join", "kill", "join"])
        self.assertFalse(worker.is_alive())
        self.assertTrue(gba.q_message.empty())
        self.assertEqual(gba._is_running.value, 0)


if __name__ == "__main__":
    unittest.main()

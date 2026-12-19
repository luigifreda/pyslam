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

Tests for scene_from_views sessions (views added over time) and the SOLV3R wrapper.

The fake reconstructors answer every run in a different random similarity gauge, as a feed-forward
model does (frame of the first image of the batch, arbitrary scale), so the tests check that a
session keeps the gauge of its first estimate. No network weights are needed, except for the
test marked gpu/slow, which runs the released SOLV3R weights.
"""

import importlib
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trimesh")

from pyslam.scene_from_views.scene_from_views_base import (  # noqa: E402
    SceneFromViewsBase,
    SceneFromViewsResult,
)
from pyslam.scene_from_views.scene_from_views_session import (  # noqa: E402
    BufferedSession,
    fit_sim3_from_poses,
    point_cloud_from_depth,
    transform_pose,
)

H, W, F = 12, 16, 10.0
K_TRUE = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])


def _rot(rx, ry, rz):
    def axis(a, i, j):
        R = np.eye(3)
        R[i, i] = R[j, j] = np.cos(a)
        R[i, j], R[j, i] = -np.sin(a), np.sin(a)
        return R

    return axis(rz, 0, 1) @ axis(ry, 2, 0) @ axis(rx, 1, 2)


def _true_pose(v):
    """Ground-truth camera-to-world of view v (view 0 = identity)."""
    T = np.eye(4)
    T[:3, :3] = _rot(0.05 * v, 0.1 * v, 0.02 * v)
    T[:3, 3] = [0.3 * v, 0.05 * v * v, 0.1 * v]
    return T


def _true_depth(v):
    yy, xx = np.mgrid[0:H, 0:W]
    return 2.0 + 0.1 * v + 0.05 * np.sin(xx + v) + 0.03 * np.cos(yy)


def _image(v):
    """View v is recognized by its pixel value."""
    return np.full((H, W, 3), 10 + v, dtype=np.uint8)


def _view_of(img):
    return int(np.asarray(img).reshape(-1)[0]) - 10


def _random_sim3(rng):
    return float(rng.uniform(0.5, 2.0)), _rot(*rng.uniform(-np.pi, np.pi, 3)), rng.uniform(-3, 3, 3)


def _assert_pose_close(a, b, atol=1e-6):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=atol)


# ---------------------------------------------------------------------------
# Similarity fit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_views", [1, 2, 5])
def test_fit_sim3_from_poses_recovers_similarity(num_views):
    rng = np.random.default_rng(num_views)
    s, R, t = _random_sim3(rng)
    src = [_true_pose(v) for v in range(num_views)]
    dst = [transform_pose(T, s, R, t) for T in src]
    src_d = [_true_depth(v) for v in range(num_views)]
    dst_d = [d * s for d in src_d]

    s_est, R_est, t_est = fit_sim3_from_poses(src, dst, src_d, dst_d)
    assert s_est == pytest.approx(s, rel=1e-9)
    np.testing.assert_allclose(R_est, R, atol=1e-9)
    np.testing.assert_allclose(t_est, t, atol=1e-9)

    if num_views >= 2:  # without depths the scale comes from the camera centres
        s_est, R_est, t_est = fit_sim3_from_poses(src, dst)
        assert s_est == pytest.approx(s, rel=1e-9)
        np.testing.assert_allclose(t_est, t, atol=1e-9)
    else:  # one view and no depth: the scale is not observable and stays 1
        s_est, _, _ = fit_sim3_from_poses(src, dst)
        assert s_est == 1.0


def test_point_cloud_from_depth_matches_back_projection():
    T = _true_pose(3)
    d = _true_depth(3)
    pc = point_cloud_from_depth(d, K_TRUE, T)
    assert len(pc.vertices) == H * W
    # back to camera frame: z equals the depth
    pts_cam = (np.asarray(pc.vertices) - T[:3, 3]) @ T[:3, :3]
    np.testing.assert_allclose(pts_cam[:, 2], d.reshape(-1), atol=1e-9)


# ---------------------------------------------------------------------------
# BufferedSession (generic fallback)
# ---------------------------------------------------------------------------


class _FakeReconstructor(SceneFromViewsBase):
    """reconstruct() answers each run in a new random similarity gauge."""

    def __init__(self, seed=0):
        super().__init__()
        self.rng = np.random.default_rng(seed)
        self.runs = []  # view ids of each run

    def reconstruct(self, images, as_pointcloud=True, **kwargs):
        views = [_view_of(img) for img in images]
        self.runs.append(views)
        s, R, t = _random_sim3(self.rng)
        poses = [transform_pose(_true_pose(v), s, R, t) for v in views]
        depths = [_true_depth(v) * s for v in views]
        return SceneFromViewsResult(
            camera_poses=poses,
            processed_images=[np.asarray(img) for img in images],
            depth_predictions=depths,
            point_clouds=[point_cloud_from_depth(d, K_TRUE, T) for d, T in zip(depths, poses)],
            intrinsics=[K_TRUE.copy() for _ in views],
            confidences=[np.ones((H, W)) for _ in views],
        )


def _gauge_of_first_run(session_result, first_view=0):
    """Similarity from ground truth to the session gauge, from the estimate of the first view."""
    i = session_result.view_ids.index(first_view)
    T_est = np.asarray(session_result.camera_poses[i])
    T_true = _true_pose(first_view)
    s = float(np.median(session_result.depth_predictions[i] / _true_depth(first_view)))
    R = T_est[:3, :3] @ T_true[:3, :3].T
    t = T_est[:3, 3] - s * R @ T_true[:3, 3]
    return s, R, t


def test_create_session_defaults_to_buffered_session():
    rec = _FakeReconstructor()
    assert isinstance(rec.create_session(), BufferedSession)
    assert isinstance(rec.create_session("streaming"), BufferedSession)
    with pytest.raises(ValueError):
        rec.create_session("batch")


def test_buffered_incremental_session_keeps_the_first_gauge():
    rec = _FakeReconstructor(seed=1)
    session = rec.create_session("incremental")
    assert session.add_views([_image(v) for v in range(3)]) == [0, 1, 2]
    assert session.add_views([_image(3)]) == [3]
    assert session.add_views([_image(4), _image(5)]) == [4, 5]
    assert rec.runs[-1] == [0, 1, 2, 3, 4, 5]  # incremental: every view in every run

    res = session.result()
    assert res.view_ids == [0, 1, 2, 3, 4, 5]
    assert res.updated_view_ids == [0, 1, 2, 3, 4, 5]
    s, R, t = _gauge_of_first_run(res)
    for v, T in zip(res.view_ids, res.camera_poses):
        _assert_pose_close(T, transform_pose(_true_pose(v), s, R, t))
        np.testing.assert_allclose(res.depth_predictions[v], _true_depth(v) * s, atol=1e-9)
    # world points of all runs agree with the session poses
    for v, pc in zip(res.view_ids, res.point_clouds):
        expected = point_cloud_from_depth(res.depth_predictions[v], K_TRUE, res.camera_poses[v])
        np.testing.assert_allclose(pc.vertices, expected.vertices, atol=1e-6)
    assert len(res.global_point_cloud.vertices) == 6 * H * W
    assert len(res.processed_images) == len(res.camera_poses)


def test_buffered_streaming_session_window_anchors_and_memory():
    rec = _FakeReconstructor(seed=2)
    session = rec.create_session("streaming", anchors=2, window=3, keep_dense=False)
    assert session.capabilities.bounded_memory

    first_poses = {}
    for v in range(8):
        answered = session.add_views([_image(v)])
        assert answered == [v]
        assert len(rec.runs[-1]) <= 2 + 3  # bounded run
        assert rec.runs[-1][:2] == [0, 1][: len(rec.runs[-1][:2])]  # anchors in every run
        res = session.result()
        first_poses.setdefault(v, res.camera_poses[res.view_ids.index(v)])
        if v >= 2:  # anchors are held once complete
            assert 0 not in res.updated_view_ids and 1 not in res.updated_view_ids

    res = session.result()
    assert res.view_ids == list(range(8))
    assert rec.runs[-1] == [0, 1, 5, 6, 7]
    # every estimate (held, left the window, or in it) is in the gauge of the first run
    s, R, t = _gauge_of_first_run(session.result(view_ids=[0]))
    for v, T, T0 in zip(res.view_ids, res.camera_poses, res.poses_at_arrival):
        _assert_pose_close(T, transform_pose(_true_pose(v), s, R, t))
        _assert_pose_close(T0, first_poses[v])
    # views that left the window kept their pose but dropped their dense data (keep_dense=False)
    assert res.depth_predictions is None and res.processed_images == []
    assert set(session._images) == {0, 1, 5, 6, 7}


def test_buffered_session_min_views_buffers_until_first_run():
    rec = _FakeReconstructor(seed=3)
    session = rec.create_session("incremental", min_views=2)
    assert session.add_views([_image(0)]) == []
    assert rec.runs == []
    assert session.add_views([_image(1)]) == [0, 1]
    with pytest.raises(ValueError):
        session.add_views([_image(2)], view_ids=[1])  # id already used
    session.reset()
    assert session.num_views == 0


# ---------------------------------------------------------------------------
# SOLV3R wrapper (fake solv3r API)
# ---------------------------------------------------------------------------


def _import_solv3r_wrapper():
    try:
        return importlib.import_module("pyslam.scene_from_views.scene_from_views_solv3r")
    except Exception as e:  # missing optional dependency
        pytest.skip(f"cannot import the SOLV3R wrapper: {e}")


class _Ctx:
    def __init__(self, x0, H, W):
        self.x0, self.H, self.W = x0, H, W

    @property
    def S(self):
        return self.x0.shape[0]


class _FakeSolv3RModel:
    """
    State z (S, 2): column 0 = view id (from the image), column 1 = solve progress.
    The decoded scale drifts with the number of views in the solve, as a new gauge would.
    """

    def __init__(self):
        self.steps = 0

    def encode(self, images, reference_first=True):
        S, _, h, w = images.shape
        ids = torch.round(images[:, 0, 0, 0] * 255 - 10)
        return _Ctx(torch.stack([ids, torch.zeros(S)], dim=1), h, w)

    def start(self, ctx):
        return ctx.x0.clone()

    def add_views(self, z, ctx, images):
        new = self.encode(images, reference_first=False)
        return torch.cat([z, self.start(new)]), _Ctx(torch.cat([ctx.x0, new.x0]), ctx.H, ctx.W)

    def step(self, z, ctx):
        self.steps += 1
        z = z.clone()
        z[:, 1] = z[:, 1] + 0.5 * (1 - z[:, 1])  # converges to 1
        return z

    def solve(self, ctx, calls, z=None):
        z = self.start(ctx) if z is None else z
        for _ in range(calls):
            z = self.step(z, ctx)
        return z

    def decode(self, z, ctx):
        scale = 1.0 + 0.1 * z.shape[0]
        ids = z[:, 0].round().int().tolist()
        depth = torch.tensor(np.stack([_true_depth(v) * scale for v in ids]), dtype=torch.float32)
        poses = torch.tensor(np.stack([_true_pose(v) for v in ids]), dtype=torch.float32)
        poses[:, :3, 3] *= scale
        pts = np.stack(
            [
                np.asarray(point_cloud_from_depth(d.numpy(), K_TRUE, T.numpy()).vertices).reshape(H, W, 3)
                for d, T in zip(depth, poses)
            ]
        )
        conf = torch.ones(len(ids), ctx.H, ctx.W) * 2
        return {
            "depth": depth[..., None],
            "depth_conf": conf,
            "world_points": torch.tensor(pts, dtype=torch.float32),
            "world_points_conf": conf,
            "pose_enc": poses.reshape(len(ids), 16),  # the fake cameras_from_pose_enc decodes it
        }


def _fake_solv3r_api():
    import contextlib

    return types.SimpleNamespace(
        cameras_from_pose_enc=lambda pose_enc, hw: (
            pose_enc.reshape(-1, 4, 4),
            torch.tensor(K_TRUE, dtype=torch.float32).expand(pose_enc.shape[0], 3, 3),
        ),
        autocast=contextlib.nullcontext,
        model_size=lambda h, w, long_side=504: (H, W),
        resize=lambda x, size: torch.nn.functional.interpolate(x, size=size, mode="nearest"),
    )


@pytest.fixture
def solv3r_rec(monkeypatch):
    mod = _import_solv3r_wrapper()
    monkeypatch.setattr(mod, "_solv3r", _fake_solv3r_api)
    rec = object.__new__(mod.SceneFromViewsSolv3r)
    SceneFromViewsBase.__init__(rec)
    rec.device = torch.device("cpu")
    rec.model = _FakeSolv3RModel()
    rec.calls, rec.adaptive_tol, rec.min_calls, rec.max_calls = 4, None, 2, 64
    rec.conf_thres, rec.long_side = 0.0, 504
    return mod, rec


@pytest.mark.parametrize("num_views", [1, 3])
def test_solv3r_reconstruct_shapes_and_poses(solv3r_rec, num_views):
    mod, rec = solv3r_rec
    result = rec.reconstruct([_image(v) for v in range(num_views)])
    scale = 1.0 + 0.1 * num_views
    assert len(result.camera_poses) == num_views
    for v in range(num_views):
        expected = _true_pose(v)
        expected[:3, 3] *= scale
        _assert_pose_close(result.camera_poses[v], expected, atol=1e-5)  # c2w, no inversion
        assert result.depth_predictions[v].shape == (H, W)
        assert result.intrinsics[v].shape == (3, 3)
        assert result.processed_images[v].dtype == np.uint8
    assert len(result.global_point_cloud.vertices) == num_views * H * W


def test_solv3r_adaptive_solve_stops_early(solv3r_rec):
    mod, rec = solv3r_rec
    ctx = rec.model.encode(rec.preprocess_images([_image(0), _image(1)]))
    _, calls = rec._solve(ctx, adaptive_tol=0.05)
    assert rec.min_calls <= calls < rec.max_calls


def test_solv3r_incremental_session_keeps_the_first_gauge(solv3r_rec):
    mod, rec = solv3r_rec
    session = rec.create_session("incremental", calls=2)
    assert isinstance(session, mod.Solv3rIncrementalSession)
    assert session.capabilities.native and session.capabilities.refinable
    assert session.add_views([_image(0), _image(1)]) == [0, 1]
    assert session.add_views([_image(2)]) == [2]
    assert session.add_views([_image(3), _image(4)]) == [3, 4]
    steps = rec.model.steps
    assert session.refine(3) == [0, 1, 2, 3, 4]
    assert rec.model.steps == steps + 3

    res = session.result()
    scale0 = 1.0 + 0.1 * 2  # gauge of the first update (two views)
    for v, T in zip(res.view_ids, res.camera_poses):
        expected = _true_pose(v)
        expected[:3, 3] *= scale0
        _assert_pose_close(T, expected, atol=1e-4)
        np.testing.assert_allclose(res.depth_predictions[v], _true_depth(v) * scale0, rtol=1e-5)
    # native=False gives the generic session
    assert isinstance(rec.create_session("incremental", native=False), BufferedSession)


def test_solv3r_incremental_session_refine_calls(solv3r_rec):
    _, rec = solv3r_rec
    session = rec.create_session("incremental", calls=2)
    session.add_views([_image(0), _image(1)])
    steps = rec.model.steps
    assert session.refine(0) == []  # no solver call, no update
    assert rec.model.steps == steps
    assert session.refine() == [0, 1]  # default: the calls of the session, not of the wrapper
    assert rec.model.steps == steps + 2


def test_solv3r_incremental_session_failed_update_can_be_retried(solv3r_rec, monkeypatch):
    _, rec = solv3r_rec
    session = rec.create_session("incremental", calls=2)
    session.add_views([_image(0), _image(1)])

    def fail(*args, **kwargs):
        raise RuntimeError("out of memory")

    with monkeypatch.context() as m:
        m.setattr(rec, "_solve", fail)
        with pytest.raises(RuntimeError):
            session.add_views([_image(2)], view_ids=[2])
    assert session._order == [0, 1] and len(session._images) == 2  # the solve is unchanged
    assert session.add_views([_image(2)], view_ids=[2]) == [2]
    assert session.result().view_ids == [0, 1, 2]


# ---------------------------------------------------------------------------
# SOLV3R with the released weights (GPU)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.slow
def test_solv3r_real_weights_reconstruct_and_sessions():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    mod = _import_solv3r_wrapper()
    try:
        mod._solv3r()
    except Exception as e:
        pytest.skip(f"solv3r not installed: {e}")
    import glob
    import os

    import cv2

    folder = os.path.join(mod.__file__.rsplit("/pyslam/", 1)[0], "thirdparty/solv3r/examples/data")
    seqs = sorted(glob.glob(os.path.join(folder, "*")))
    paths = sorted(glob.glob(os.path.join(seqs[0], "*.jpg")) + glob.glob(os.path.join(seqs[0], "*.png")))[:12] if seqs else []
    if len(paths) < 10:
        pytest.skip("SOLV3R example images not found")
    images = [cv2.imread(p) for p in paths]

    rec = mod.SceneFromViewsSolv3r(device="cuda")
    result = rec.reconstruct(images[:6])
    assert len(result.camera_poses) == 6
    np.testing.assert_allclose(result.camera_poses[0], np.eye(4), atol=1e-2)  # frame of view 0
    assert all(np.isfinite(d).all() and (d > 0).mean() > 0.9 for d in result.depth_predictions)

    inc = rec.create_session("incremental", calls=8)
    inc.add_views(images[:4])
    inc.add_views(images[4:8])
    res = inc.result()
    assert res.view_ids == list(range(8)) and len(res.camera_poses) == 8

    stream = rec.create_session("streaming", config="S4")
    answered = []
    for img in images:
        answered += stream.add_views([img])
    assert answered == list(range(len(images)))  # every frame answered once the anchors are in
    res = stream.result()
    np.testing.assert_allclose(res.poses_at_arrival[0], np.eye(4), atol=1e-6)
    assert len(res.depth_predictions) == len(images)

    # the session reports exactly what SOLV3R's own streaming API reports
    import solv3r

    x = rec.preprocess_images(images).to(rec.device)
    ref = solv3r.run_stream(rec.model, list(x), config="S4")
    np.testing.assert_allclose(np.asarray(res.poses_at_arrival), ref.c2w, atol=1e-6)
    np.testing.assert_allclose(np.asarray(res.camera_poses), ref.c2w_exit, atol=1e-6)

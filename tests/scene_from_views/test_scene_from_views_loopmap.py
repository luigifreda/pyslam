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

Tests of the LOOPMAP wrapper (pyslam.scene_from_views.scene_from_views_loopmap).

- Fake LoopMap API: preprocessing grid and color order, stopping arguments, output mapping
  (camera-to-world, no inversion), point masks, factory and generic session. No loopmap package
  needed.
- Real loopmap package with a tiny random model on CPU: the wrapper returns exactly what
  LoopMapper.loop() returns, and preprocesses exactly as loopmap.load_images(). No weights needed.
- Released weights (gpu/slow): skipped unless the gated Hugging Face weights are accessible.
"""

import importlib
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trimesh")

from pyslam.scene_from_views.scene_from_views_base import SceneFromViewsBase  # noqa: E402
from pyslam.scene_from_views.scene_from_views_session import BufferedSession  # noqa: E402

PATCH = 16


def _import_wrapper():
    try:
        return importlib.import_module("pyslam.scene_from_views.scene_from_views_loopmap")
    except Exception as e:  # missing optional dependency
        pytest.skip(f"cannot import the LOOPMAP wrapper: {e}")


def _import_loopmap_or_skip():
    mod = _import_wrapper()
    try:
        mod._loopmap.cache_clear()
        mod._loopmap()
    except Exception as e:
        pytest.skip(f"loopmap not installed (thirdparty/loopmap): {e}")
    import loopmap

    return mod, loopmap


# ---------------------------------------------------------------------------
# Synthetic scene: view v is recognized by its (constant) pixel value
# ---------------------------------------------------------------------------


def _rot(rx, ry, rz):
    def axis(a, i, j):
        R = np.eye(3)
        R[i, i] = R[j, j] = np.cos(a)
        R[i, j], R[j, i] = -np.sin(a), np.sin(a)
        return R

    return axis(rz, 0, 1) @ axis(ry, 2, 0) @ axis(rx, 1, 2)


def _true_pose(v):
    """Camera-to-world of view v (view 0 = identity, as LoopMap returns)."""
    T = np.eye(4)
    T[:3, :3] = _rot(0.05 * v, 0.1 * v, 0.02 * v)
    T[:3, 3] = [0.3 * v, 0.05 * v * v, 0.1 * v]
    return T


def _true_depth(v, h, w):
    yy, xx = np.mgrid[0:h, 0:w]
    return 2.0 + 0.1 * v + 0.05 * np.sin(xx + v) + 0.03 * np.cos(yy)


def _K(h, w):
    return np.array([[0.8 * w, 0, (w - 1) / 2], [0, 0.8 * w, (h - 1) / 2], [0, 0, 1.0]])


def _world_points(depth, K, c2w):
    h, w = depth.shape
    yy, xx = np.mgrid[0:h, 0:w]
    rays = np.stack([(xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], np.ones_like(depth)], -1)
    pts = rays * depth[..., None]
    return pts @ c2w[:3, :3].T + c2w[:3, 3]


def _image(v, h=48, w=64):
    """BGR image of view v: constant, with distinct channels (B=10+v, G=100, R=200)."""
    img = np.empty((h, w, 3), dtype=np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = 10 + v, 100, 200
    return img


class _FakeMapper:
    """LoopMapper.loop() on the synthetic scene; records the arguments of every call."""

    def __init__(self, scale=1.0):
        self.scale = scale
        self.calls = []

    def loop(self, images, *, max_steps=None, adaptive_stopping=None, **kwargs):
        self.calls.append(dict(max_steps=max_steps, adaptive_stopping=adaptive_stopping, **kwargs))
        V, _, h, w = images.shape
        ids = [int(round(float(images[i, 2, 0, 0]) * 255)) - 10 for i in range(V)]  # blue channel
        K = _K(h, w)
        c2w = np.stack([_true_pose(v) for v in ids])
        c2w[:, :3, 3] *= self.scale
        depth = np.stack([_true_depth(v, h, w) * self.scale for v in ids])
        pts = np.stack([_world_points(d, K, T) for d, T in zip(depth, c2w)])
        rec = types.SimpleNamespace(
            camera_to_world=torch.tensor(c2w, dtype=torch.float32),
            intrinsics=torch.tensor(np.stack([K] * V), dtype=torch.float32),
            depth=torch.tensor(depth, dtype=torch.float32),
            points=torch.tensor(pts, dtype=torch.float32),
            refinement_steps=3,
        )
        return types.SimpleNamespace(stop_result=rec, stop_step=3, executed_steps=3, stopped=True)


def _fake_inference_size_hw(height, width, *, long_side=512, patch_size=16):
    scale = long_side / max(height, width)
    return tuple(max(patch_size, int(np.floor(s * scale / patch_size + 0.5)) * patch_size) for s in (height, width))


def _fake_api(edge_mask=None):
    return types.SimpleNamespace(
        AdaptiveStoppingConfig=lambda **kw: ("config", kw),
        MemoryEfficientInference=object,
        inference_size_hw=_fake_inference_size_hw,
        non_edge_masks=(lambda pts, c2w: np.ones(pts.shape[:-1], bool)) if edge_mask is None else edge_mask,
    )


def _make_rec(mod, mapper=None, **settings):
    rec = object.__new__(mod.SceneFromViewsLoopMap)
    SceneFromViewsBase.__init__(rec)
    rec.device = torch.device("cpu")
    rec.mapper = mapper if mapper is not None else _FakeMapper()
    rec.max_steps, rec.adaptive_stopping, rec.adaptive_cutoff = None, True, None
    rec.long_side, rec.resize_policy, rec.filter_edges = 64, "strict", True
    for k, v in settings.items():
        setattr(rec, k, v)
    return rec


@pytest.fixture
def loopmap_rec(monkeypatch):
    mod = _import_wrapper()
    monkeypatch.setattr(mod, "_loopmap", _fake_api)
    return mod, _make_rec(mod)


# ---------------------------------------------------------------------------
# Fake API
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_views", [1, 3])
def test_loopmap_reconstruct_shapes_and_poses(loopmap_rec, num_views):
    mod, rec = loopmap_rec
    result = rec.reconstruct([_image(v) for v in range(num_views)])
    h, w = 48, 64  # 48x64 at long side 64 stays 48x64 (multiples of 16)
    assert len(result.camera_poses) == num_views
    for v in range(num_views):
        np.testing.assert_allclose(result.camera_poses[v], _true_pose(v), atol=1e-6)  # c2w as is
        np.testing.assert_allclose(result.depth_predictions[v], _true_depth(v, h, w), rtol=1e-6)
        np.testing.assert_allclose(result.intrinsics[v], _K(h, w), rtol=1e-6)
        img = result.processed_images[v]
        assert img.dtype == np.uint8 and img.shape == (h, w, 3)
        np.testing.assert_array_equal(img[0, 0], [10 + v, 100, 200])  # BGR, as the input
    assert result.confidences is None
    assert len(result.global_point_cloud.vertices) == num_views * h * w
    assert all(len(pc.vertices) == h * w for pc in result.point_clouds)


def test_loopmap_preprocess_grid_and_inputs(loopmap_rec):
    mod, rec = loopmap_rec
    rec.long_side = 512
    x = rec.preprocess_images([np.zeros((480, 640, 3), np.uint8)] * 2)
    assert tuple(x.shape) == (2, 3, 384, 512) and x.dtype == torch.float32
    x = rec.preprocess_images([np.zeros((640, 480, 3), np.uint8)])  # portrait
    assert tuple(x.shape[-2:]) == (512, 384)
    assert all(s % PATCH == 0 for s in rec.model_size(np.zeros((375, 1242, 3))))  # KITTI-like
    # gray and BGRA inputs
    gray = np.full((48, 64), 77, np.uint8)
    bgra = np.dstack([_image(1), np.full((48, 64), 255, np.uint8)])
    x = rec.preprocess_images([gray, bgra])
    np.testing.assert_allclose(x[0, :, 0, 0].numpy(), [77 / 255] * 3, atol=1e-6)
    np.testing.assert_allclose(x[1, :, 0, 0].numpy(), [200 / 255, 100 / 255, 11 / 255], atol=1e-6)  # RGB
    assert float(x.min()) >= 0 and float(x.max()) <= 1


def test_loopmap_preprocess_aspect_ratio_policy(loopmap_rec):
    mod, rec = loopmap_rec
    views = [np.zeros((48, 64, 3), np.uint8), np.zeros((64, 64, 3), np.uint8)]
    with pytest.raises(ValueError, match="aspect ratio"):
        rec.preprocess_images(views)
    x = rec.preprocess_images(views, resize_policy="stretch")
    assert tuple(x.shape) == (2, 3, 48, 64)  # every view takes the first view's grid


def test_loopmap_stopping_arguments(loopmap_rec):
    mod, rec = loopmap_rec
    images = [_image(0), _image(1)]
    rec.reconstruct(images)
    assert rec.mapper.calls[-1] == dict(max_steps=None, adaptive_stopping=None)  # LoopMap's default
    rec.reconstruct(images, adaptive_stopping=False, max_steps=8)
    assert rec.mapper.calls[-1] == dict(max_steps=8, adaptive_stopping=False)
    rec.reconstruct(images, adaptive_cutoff=0.2, max_steps=16)
    assert rec.mapper.calls[-1] == dict(max_steps=16, adaptive_stopping=("config", {"cutoff": 0.2}))
    with pytest.raises(ValueError, match="max_steps"):
        rec.reconstruct(images, adaptive_stopping=False)


def test_loopmap_point_masks(monkeypatch):
    mod = _import_wrapper()
    drop_first_row = lambda pts, c2w: np.broadcast_to(np.arange(pts.shape[1])[None, :, None] > 0, pts.shape[:-1])
    monkeypatch.setattr(mod, "_loopmap", lambda: _fake_api(edge_mask=drop_first_row))

    class _BadPixels(_FakeMapper):
        def loop(self, images, **kwargs):
            out = super().loop(images, **kwargs)
            out.stop_result.depth[0, 5, 5] = -1.0  # behind the camera
            out.stop_result.points[0, 6, 6] = float("nan")
            return out

    rec = _make_rec(mod, mapper=_BadPixels())
    h, w = 48, 64
    result = rec.reconstruct([_image(0)])
    assert len(result.global_point_cloud.vertices) == (h - 1) * w - 2  # edges and bad pixels out
    result = rec.reconstruct([_image(0)], filter_edges=False)
    assert len(result.global_point_cloud.vertices) == h * w - 2
    assert np.isfinite(result.global_point_cloud.vertices).all()


def test_loopmap_sessions_are_buffered(loopmap_rec):
    mod, rec = loopmap_rec
    session = rec.create_session("incremental")
    assert isinstance(session, BufferedSession)
    assert session.add_views([_image(0), _image(1)]) == [0, 1]
    assert session.add_views([_image(2)]) == [2]
    res = session.result()
    assert res.view_ids == [0, 1, 2]
    for v, T in zip(res.view_ids, res.camera_poses):
        np.testing.assert_allclose(T, _true_pose(v), atol=1e-5)  # same scale in every run


def test_loopmap_load_mapper_dispatch(monkeypatch, tmp_path):
    mod = _import_wrapper()
    calls = []

    class _GatedRepoError(Exception):
        pass

    class _Mapper:
        @classmethod
        def from_checkpoint(cls, path, device=None):
            calls.append(("checkpoint", str(path)))
            return cls()

        @classmethod
        def from_pretrained(cls, repo, device=None):
            calls.append(("pretrained", repo))
            if repo == "gated/repo":
                raise _GatedRepoError("401")
            return cls()

    _GatedRepoError.__name__ = "GatedRepoError"
    api = _fake_api()
    api.LoopMapper = _Mapper
    monkeypatch.setattr(mod, "_loopmap", lambda: api)
    rec = object.__new__(mod.SceneFromViewsLoopMap)
    rec.device = torch.device("cpu")

    ckpt = tmp_path / "loopmap.safetensors"
    ckpt.write_bytes(b"")
    rec._load_mapper(str(ckpt))
    rec._load_mapper(None)
    rec._load_mapper("someone/loopmap-finetune")
    assert calls == [
        ("checkpoint", str(ckpt)),
        ("pretrained", mod.LOOPMAP_HF_REPO),
        ("pretrained", "someone/loopmap-finetune"),
    ]
    with pytest.raises(RuntimeError, match="hf auth login"):
        rec._load_mapper("gated/repo")


def test_factory_creates_loopmap(monkeypatch):
    from pyslam.scene_from_views import SceneFromViewsType, scene_from_views_factory

    mod = _import_wrapper()
    captured = {}

    class _Fake:
        def __init__(self, device=None, **kwargs):
            captured.update(device=device, **kwargs)

    monkeypatch.setattr(mod, "SceneFromViewsLoopMap", _Fake)
    assert SceneFromViewsType.from_string("LOOPMAP") is SceneFromViewsType.LOOPMAP
    rec = scene_from_views_factory(SceneFromViewsType.LOOPMAP, device="cpu", max_steps=8)
    assert isinstance(rec, _Fake) and captured == dict(device="cpu", max_steps=8)


# ---------------------------------------------------------------------------
# Real loopmap package, tiny random model on CPU (no weights)
# ---------------------------------------------------------------------------

# Same tiny model as loopmap's tests/conftest.py (make_tiny_model): random weights that decode
# valid cameras. Copied because loopmap's `tests` package name clashes with pyslam's.
TINY_MODEL_CONFIG = dict(
    patch_size=16,
    embed_dim=64,
    depth=4,
    num_heads=4,
    register_attention_block_indices=[1],
    cached_layer_indices=(0, 1, 2, 3),
)


def _tiny_mapper(loopmap):
    from torch import nn

    torch.manual_seed(0)
    model = loopmap.LoopMap(**TINY_MODEL_CONFIG)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(".gamma"):
                parameter.fill_(0.1)
        model.token_fusion.weight.add_(0.05 * torch.randn_like(model.token_fusion.weight))
        camera_output = [m for m in model.camera_head.modules() if isinstance(m, nn.Linear)][-1]
        camera_output.bias[3] += 1.0
        camera_output.bias[7:9] += 1.0
    return loopmap.LoopMapper(model.eval(), device="cpu")


def _textured_images(n, h=60, w=80, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (h, w + 4 * n, 3), dtype=np.uint8)
    return [np.ascontiguousarray(base[:, 4 * i : 4 * i + w]) for i in range(n)]  # shifted crops


def test_loopmap_real_api_tiny_model_matches_loopmapper():
    mod, loopmap = _import_loopmap_or_skip()
    rec = _make_rec(mod, mapper=_tiny_mapper(loopmap))
    images = _textured_images(3)
    # a random model's geometry is all depth/normal edges: keep every point here (the edge filter
    # is covered by test_loopmap_point_masks)
    result = rec.reconstruct(images, adaptive_stopping=False, max_steps=2, filter_edges=False)

    x = rec.preprocess_images(images)
    ref = rec.mapper.loop(x, max_steps=2, adaptive_stopping=False).stop_result.to_numpy()
    V, h, w = ref["depth"].shape
    assert (V, h, w) == (3, 48, 64)
    np.testing.assert_allclose(np.stack(result.camera_poses), ref["camera_to_world"], atol=1e-6)
    np.testing.assert_allclose(np.stack(result.intrinsics), ref["intrinsics"], atol=1e-6)
    np.testing.assert_allclose(np.stack(result.depth_predictions), ref["depth"], atol=1e-6)
    np.testing.assert_allclose(result.camera_poses[0], np.eye(4), atol=1e-5)  # frame of view 0
    # every kept point is a predicted world point of its view
    masks = rec._point_masks({**ref, "filter_edges": False})
    assert masks.mean() > 0.9
    for i, pc in enumerate(result.point_clouds):
        np.testing.assert_allclose(pc.vertices, ref["points"][i][masks[i]], atol=1e-6)
    assert len(result.global_point_cloud.vertices) == int(masks.sum())


def test_loopmap_preprocess_matches_load_images(tmp_path):
    mod, loopmap = _import_loopmap_or_skip()
    import cv2

    rec = _make_rec(mod, long_side=512)
    images = _textured_images(2, h=120, w=160)
    paths = []
    for i, img in enumerate(images):
        paths.append(tmp_path / f"{i}.png")
        cv2.imwrite(str(paths[-1]), img)  # BGR on disk, RGB once loaded by loopmap
    ours = rec.preprocess_images(images)
    theirs = loopmap.load_images(paths, long_side=512)
    assert ours.shape == theirs.shape
    np.testing.assert_allclose(ours.numpy(), theirs.numpy(), atol=1e-6)


# ---------------------------------------------------------------------------
# Released weights (GPU)
# ---------------------------------------------------------------------------


def _released_weights_or_skip():
    try:
        from huggingface_hub import get_hf_file_metadata, hf_hub_url

        get_hf_file_metadata(hf_hub_url("facebook/loopmap", "model.safetensors"))
    except Exception as e:
        pytest.skip(f"LoopMap weights not accessible (gated: accept the license, `hf auth login`): {e}")


@pytest.mark.gpu
@pytest.mark.slow
def test_loopmap_real_weights_reconstruct():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    mod, loopmap = _import_loopmap_or_skip()
    _released_weights_or_skip()
    import glob
    import os

    import cv2

    root = mod.__file__.rsplit("/pyslam/", 1)[0]
    seqs = sorted(glob.glob(os.path.join(root, "thirdparty/solv3r/examples/data/*")))
    paths = sorted(glob.glob(os.path.join(seqs[0], "*.jpg")) + glob.glob(os.path.join(seqs[0], "*.png")))[:6] if seqs else []
    if len(paths) < 6:
        pytest.skip("example images not found (thirdparty/solv3r/examples/data)")
    images = [cv2.imread(p) for p in paths]

    rec = mod.SceneFromViewsLoopMap(device="cuda")
    result = rec.reconstruct(images, adaptive_stopping=False, max_steps=8)
    assert len(result.camera_poses) == 6
    np.testing.assert_allclose(result.camera_poses[0], np.eye(4), atol=1e-2)  # frame of view 0
    assert all(np.isfinite(d).all() and (d > 0).mean() > 0.9 for d in result.depth_predictions)
    assert len(result.global_point_cloud.vertices) > 0.5 * sum(d.size for d in result.depth_predictions)

    # the wrapper reports exactly what LoopMap's own API reports
    x = rec.preprocess_images(images)
    ref = rec.mapper.loop(x, max_steps=8, adaptive_stopping=False).stop_result.to_numpy()
    np.testing.assert_allclose(np.stack(result.camera_poses), ref["camera_to_world"], atol=1e-5)
    np.testing.assert_allclose(np.stack(result.depth_predictions), ref["depth"], rtol=1e-5)

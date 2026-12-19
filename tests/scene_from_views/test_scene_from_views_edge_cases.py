"""
Edge cases of the scene-from-views wrappers: one or two views, gray / BGRA images, rejected views,
failed updates of a session, options given to reconstruct(), TSDF post-processing.
The networks are replaced by stubs or synthetic pair predictions (no weights, no GPU).
"""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh

import pyslam.config as config

from pyslam.scene_from_views.scene_from_views_base import (
    SceneFromViewsBase,
    SceneFromViewsResult,
    image_to_rgb,
)

H, W, FOCAL = 48, 64, 60.0


def _pose(yaw=0.0, t=(0.0, 0.0, 0.0)):
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    T[:3, 3] = t
    return T


def _plane_view(c2w, normal=(0.1, -0.2, -1.0), offset=-3.0, shift=0.0):
    """Depth (H, W) and camera-frame points (H, W, 3) of the plane n.X = offset (+ a bias)."""
    v, u = np.mgrid[:H, :W].astype(np.float64)
    rays = np.stack([(u - W / 2) / FOCAL, (v - H / 2) / FOCAL, np.ones_like(u)], axis=-1)
    n = np.asarray(normal)
    depth = (offset - n @ c2w[:3, 3]) / (rays @ c2w[:3, :3].T @ n) + shift
    return depth, rays * depth[..., None]


def _transform(T, pts):
    return pts @ T[:3, :3].T + T[:3, 3]


def _pair_input(c2w_1, conf_01=5.0, conf_10=3.0):
    """Exact DUSt3R-like predictions of both orders of a pair; camera 0 is the world."""
    from pyslam.scene_from_views.optimizers import PairPrediction, SceneOptimizerInput

    poses = [np.eye(4), c2w_1]
    cam = [_plane_view(T)[1] for T in poses]
    f32 = lambda x: torch.from_numpy(np.asarray(x, dtype=np.float32))
    preds = []
    for i, j, conf in ((0, 1, conf_01), (1, 0, conf_10)):
        j_in_i = _transform(np.linalg.inv(poses[i]) @ poses[j], cam[j])
        image = torch.zeros(3, H, W)
        preds.append(
            PairPrediction(
                image_idx_i=i,
                image_idx_j=j,
                pts3d_i=f32(cam[i]),
                pts3d_j=f32(j_in_i),
                conf_i=torch.full((H, W), conf),
                conf_j=torch.full((H, W), conf),
                image_i=image,
                image_j=image,
            )
        )
    return SceneOptimizerInput(
        pairs=[], pair_predictions=preds, images=[torch.zeros(1, 3, H, W)] * 2
    )


# ---------------------------------------------------------------------------
# Two views: dense optimizer (PairViewer)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("conf_01, conf_10", [(5.0, 3.0), (3.0, 5.0)])
def test_dense_optimizer_two_views(conf_01, conf_10):
    from pyslam.scene_from_views.optimizers import DenseSceneOptimizer

    c2w_1 = _pose(0.2, (0.5, 0.1, -0.2))
    scene = (
        DenseSceneOptimizer(device="cpu")
        .optimize(_pair_input(c2w_1, conf_01, conf_10), verbose=False)
        .scene
    )
    poses = scene.get_im_poses().numpy().astype(np.float64)
    np.testing.assert_allclose(np.linalg.inv(poses[0]) @ poses[1], c2w_1, atol=1e-3)
    np.testing.assert_allclose(scene.get_focals().numpy(), FOCAL, rtol=1e-3)


def _failing_pnp(monkeypatch, failures):
    import cv2

    real, calls = cv2.solvePnPRansac, []

    def solve(*args, **kwargs):
        calls.append(1)
        if len(calls) in failures:
            return False, None, None, None
        return real(*args, **kwargs)

    monkeypatch.setattr(cv2, "solvePnPRansac", solve)


def test_pair_viewer_pnp_failure(monkeypatch):
    from pyslam.scene_from_views.optimizers import DenseSceneOptimizer

    c2w_1 = _pose(0.2, (0.5, 0.1, -0.2))
    optimizer = DenseSceneOptimizer(device="cpu")
    # conf_01 > conf_10 selects the second PnP: when it fails, the first one is used
    _failing_pnp(monkeypatch, {2})
    scene = optimizer.optimize(_pair_input(c2w_1), verbose=False).scene
    poses = scene.get_im_poses().numpy().astype(np.float64)
    np.testing.assert_allclose(np.linalg.inv(poses[0]) @ poses[1], c2w_1, atol=1e-3)
    # both fail: an error, not identity poses
    monkeypatch.undo()
    _failing_pnp(monkeypatch, {1, 2})
    with pytest.raises(RuntimeError, match="PnP failed"):
        optimizer.optimize(_pair_input(c2w_1), verbose=False)


# ---------------------------------------------------------------------------
# TSDF post-processing
# ---------------------------------------------------------------------------


class _Scene:
    """The part of SparseGA that TSDFPostProcess uses; the depth of view 0 is biased."""

    def __init__(self, bias=0.0):
        self.c2w = [_pose(), _pose(0.15, (0.4, 0.0, 0.0)), _pose(-0.1, (-0.3, 0.1, 0.0))]
        self.n_imgs = len(self.c2w)
        self.imgs = [np.zeros((H, W, 3), dtype=np.float32)] * self.n_imgs
        self.cam2w = torch.from_numpy(np.stack(self.c2w)).float()
        self.intrinsics = torch.tensor([[FOCAL, 0, W / 2], [0, FOCAL, H / 2], [0, 0, 1.0]]).repeat(
            self.n_imgs, 1, 1
        )
        views = [_plane_view(T, shift=bias if i == 0 else 0.0) for i, T in enumerate(self.c2w)]
        self.depths = [torch.from_numpy(d).float() for d, _ in views]
        self.pts = [
            torch.from_numpy(_transform(T, p)).float() for T, (_, p) in zip(self.c2w, views)
        ]
        self.confs = [torch.full((H, W), 1.0 if i == 0 else 2.0) for i in range(self.n_imgs)]

    def get_im_poses(self):
        return self.cam2w

    def get_focals(self):
        return self.intrinsics[:, 0, 0]

    def get_principal_points(self):
        return self.intrinsics[:, :2, 2]

    def get_dense_pts3d(self, clean_depth=True, subsample=8):
        return (
            [p.reshape(-1, 3) for p in self.pts],
            [d.flatten() for d in self.depths],
            self.confs,
        )


def test_tsdf_keeps_consistent_geometry_and_cleans():
    from pyslam.scene_from_views.optimizers.tsdf_postprocess import TSDFPostProcess

    scene = _Scene()
    torch.manual_seed(0)
    tsdf = TSDFPostProcess(scene, TSDF_thresh=0.05)
    pts3d, depths, confs = tsdf.get_dense_pts3d(clean_depth=True)
    assert [c.shape for c in confs] == [(H, W)] * 3
    for i in range(3):
        # the refined points stay on the surface, in the world frame
        error = (pts3d[i].reshape(H, W, 3) - scene.pts[i]).norm(dim=-1)
        assert error.median() < 0.02


def test_tsdf_matches_upstream_and_does_not_depend_on_the_blocks(monkeypatch):
    from pyslam.scene_from_views.optimizers.tsdf_postprocess import TSDFPostProcess

    config.cfg.set_lib("mast3r")
    try:
        from mast3r.cloud_opt.tsdf_optimizer import TSDFPostProcess as Upstream
    except ImportError as e:
        pytest.skip(f"MASt3R is not available: {e}")
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)  # upstream needs a GPU
    monkeypatch.setitem(globals(), "H", 16)  # small views: 1000 samples per pixel
    monkeypatch.setitem(globals(), "W", 24)

    def run(cls):
        torch.manual_seed(0)
        return cls(_Scene(bias=0.03), TSDF_thresh=0.05).depthmaps

    ours, upstream = run(TSDFPostProcess), run(Upstream)
    for a, b in zip(ours, upstream):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=0)

    refine = TSDFPostProcess._refine_depths_with_TSDF
    monkeypatch.setattr(
        TSDFPostProcess,
        "_refine_depths_with_TSDF",
        lambda self, thresh, niter=1: refine(self, thresh, niter, max_samples=5 * W * 1000),
    )
    for a, b in zip(run(TSDFPostProcess), upstream):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=0)


# ---------------------------------------------------------------------------
# DUSt3R / MASt3R wrappers
# ---------------------------------------------------------------------------


def _wrapper(module, cls):
    try:
        mod = __import__(f"pyslam.scene_from_views.{module}", fromlist=[cls])
    except ImportError as e:
        pytest.skip(f"{module} is not available: {e}")
    return mod, object.__new__(getattr(mod, cls))  # no weights


def _dense_scene(n):
    T = [_pose(0.1 * i, (0.2 * i, 0, 0)) for i in range(n)]
    pts = [torch.from_numpy(_transform(p, _plane_view(p)[1])).float() for p in T]
    return SimpleNamespace(
        imgs=[np.full((H, W, 3), 0.5, dtype=np.float32)] * n,
        im_conf=[torch.ones(H, W)] * n,
        get_pts3d=lambda: pts,
        get_im_poses=lambda: torch.from_numpy(np.stack(T)).float(),
        get_focals=lambda: torch.full((n,), FOCAL),
    )


def _assert_one_view(result):
    for values in (
        result.camera_poses,
        result.processed_images,
        result.depth_predictions,
        result.point_clouds,
        result.intrinsics,
        result.confidences,
    ):
        assert len(values) == 1


def test_dust3r_single_image_gives_one_view():
    _, rec = _wrapper("scene_from_views_dust3r", "SceneFromViewsDust3r")
    raw = {"scene": _dense_scene(2), "min_conf_thr": 0.0, "verbose": False}
    result = rec.postprocess_results(raw, [np.zeros((H, W, 3), np.uint8)], [None])
    _assert_one_view(result)
    assert len(result.global_point_cloud.vertices) == H * W


def test_mast3r_single_image_gives_one_view():
    _, rec = _wrapper("scene_from_views_mast3r", "SceneFromViewsMast3r")
    scene = _dense_scene(2)
    raw = {
        "rgb_imgs": scene.imgs,
        "focals": scene.get_focals(),
        "cams2world": scene.get_im_poses(),
        "pts3d": [p.numpy() for p in scene.get_pts3d()],
        "confs": [np.full((H, W), 2.0)] * 2,
        "min_conf_thr": 1.0,
    }
    result = rec.postprocess_results(raw, [np.zeros((H, W, 3), np.uint8)], [None])
    _assert_one_view(result)
    assert len(result.global_point_cloud.vertices) == H * W


def test_dust3r_sparse_postprocess_verbose():
    _, rec = _wrapper("scene_from_views_dust3r", "SceneFromViewsDust3r")
    scene = _dense_scene(2)
    scene.canonical_paths = ["a", "b"]
    scene.cam2w = scene.get_im_poses()
    scene.get_dense_pts3d = lambda clean_depth: (scene.get_pts3d(), None, scene.im_conf)
    raw = {"scene": scene, "min_conf_thr": 0.0, "verbose": True}
    result = rec.postprocess_results(raw, [np.zeros((H, W, 3), np.uint8)] * 2, [None] * 2)
    assert len(result.camera_poses) == 2


def test_dust3r_sparse_correspondences_are_integer_pixels(tmp_path):
    """SparseGA indexes the images with them."""
    _, rec = _wrapper("scene_from_views_dust3r", "SceneFromViewsDust3r")
    pair = _pair_input(_pose(0.05, (0.1, 0, 0))).pair_predictions
    output = {
        "view1": {"idx": [0, 1], "img": [torch.zeros(3, H, W)] * 2},
        "view2": {"idx": [1, 0], "img": [torch.zeros(3, H, W)] * 2},
        "pred1": {"pts3d": [p.pts3d_i for p in pair], "conf": [p.conf_i for p in pair]},
        "pred2": {
            "pts3d_in_other_view": [p.pts3d_j for p in pair],
            "conf": [p.conf_j for p in pair],
        },
    }
    images = [{"img": torch.zeros(1, 3, H, W)}] * 2
    rec.create_optimizer_input(output, [], images, subsample=8, cache_dir=str(tmp_path))
    files = list((tmp_path / "corres").glob("*.pth"))
    assert files
    for f in files:
        _, (xy1, xy2, _) = torch.load(f)
        assert len(xy1) > 0
        assert not xy1.is_floating_point() and not xy2.is_floating_point()


def _optimizer_options(monkeypatch, module, cls, **kwargs):
    """The options that infer() passes to the sparse optimizer (the network is a stub)."""
    mod, rec = _wrapper(module, cls)
    seen = {}

    class Optimizer:
        def optimize(self, **options):
            seen.update(options)
            raise StopIteration  # nothing more to check

    rec.optimizer = Optimizer()
    rec.optimizer_config = {"type": "sparse_scene_optimizer"}  # no other key: fallback values
    rec.device, rec.model, rec.verbose, rec.batch_size = torch.device("cpu"), None, False, 1
    rec.min_conf_thr, rec.scenegraph_type, rec.winsize = 1.0, "complete", 1
    rec.win_cyclic, rec.refid, rec._temp_dirs = False, 0, []
    rec.TSDF_thresh, rec.use_tsdf, rec.clean_depth = 0.0, False, True
    rec.create_optimizer_input = lambda **k: None
    import mast3r.utils.path_to_dust3r  # noqa: F401
    import dust3r.inference
    import mast3r.cloud_opt.sparse_ga as sparse_ga

    monkeypatch.setattr(dust3r.inference, "inference", lambda *a, **k: {})
    monkeypatch.setattr(sparse_ga, "forward_mast3r", lambda *a, **k: ({}, None))
    views = [
        {
            "img": torch.zeros(1, 3, H, W),
            "true_shape": np.int32([[H, W]]),
            "idx": i,
            "instance": str(i),
        }
        for i in range(2)
    ]
    with pytest.raises(StopIteration):
        rec.infer(views, **kwargs)
    rec._cleanup_temp_dirs()
    return seen


@pytest.mark.parametrize(
    "module, cls",
    [
        ("scene_from_views_dust3r", "SceneFromViewsDust3r"),
        ("scene_from_views_mast3r", "SceneFromViewsMast3r"),
    ],
)
def test_sparse_options_defaults_and_overrides(monkeypatch, module, cls):
    from pyslam.scene_from_views.optimizers import DEFAULT_SPARSE_OPTIMIZER_CONFIG

    names = set(DEFAULT_SPARSE_OPTIMIZER_CONFIG) - {"type", "adaptive_scaling"}
    seen = _optimizer_options(monkeypatch, module, cls)
    assert {k: seen[k] for k in names} == {k: DEFAULT_SPARSE_OPTIMIZER_CONFIG[k] for k in names}
    seen = _optimizer_options(monkeypatch, module, cls, backend="pyslam", niter1=7)
    assert seen["backend"] == "pyslam" and seen["niter1"] == 7


# ---------------------------------------------------------------------------
# Input images and options
# ---------------------------------------------------------------------------


def test_image_to_rgb():
    bgr = np.zeros((2, 2, 3), np.uint8)
    bgr[..., 0], bgr[..., 2] = 200, 10
    bgra = np.dstack([bgr, np.full((2, 2), 7, np.uint8)])
    for img in (bgr, bgra):
        np.testing.assert_array_equal(image_to_rgb(img)[0, 0], [10, 0, 200])
    for gray in (np.full((2, 2), 9, np.uint8), np.full((2, 2, 1), 9, np.uint8)):
        np.testing.assert_array_equal(image_to_rgb(gray)[0, 0], [9, 9, 9])


@pytest.mark.parametrize(
    "module, cls",
    [
        ("scene_from_views_depth_anything_v3", "SceneFromViewsDepthAnythingV3"),
        ("scene_from_views_vggt", "SceneFromViewsVggt"),
        ("scene_from_views_vggt_robust", "SceneFromViewsVggtRobust"),
    ],
)
def test_bgra_and_gray_images_are_accepted(module, cls):
    _, rec = _wrapper(module, cls)
    rec.target_size = 56
    rng = np.random.default_rng(0)
    bgr = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
    bgra = np.dstack([bgr, np.full((H, W), 128, np.uint8)])
    a, b = (np.asarray(rec.preprocess_images([x], target_size=56)[0]) for x in (bgr, bgra))
    np.testing.assert_array_equal(a, b)
    gray = np.asarray(rec.preprocess_images([bgr[..., 0]], target_size=56)[0])
    assert gray.shape == a.shape


def test_dust3r_preprocessor_accepts_bgra_and_gray():
    from pyslam.utilities.dust3r import Dust3rImagePreprocessor

    bgr = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    bgra = np.dstack([bgr, np.full((480, 640), 128, np.uint8)])
    proc = Dust3rImagePreprocessor(inference_size=512, verbose=False, input_is_bgr=True)
    a, b, gray = (proc.preprocess_images([x])[0]["img"] for x in (bgr, bgra, bgr[..., 0]))
    assert torch.equal(a, b) and gray.shape == a.shape


def test_no_images():
    class Rec(SceneFromViewsBase):
        pass

    with pytest.raises(ValueError, match="no images"):
        Rec().reconstruct([])


def test_fast3r_unknown_precision_in_reconstruct(monkeypatch):
    mod, rec = _wrapper("scene_from_views_fast3r", "SceneFromViewsFast3r")
    stub = SimpleNamespace(inference=lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "fast3r.dust3r.inference_multiview", stub)
    rec.precision, rec.model, rec.device = "amp_fp16", None, torch.device("cpu")
    with pytest.raises(ValueError, match="unknown precision 'fp16'"):
        rec.infer([], precision="fp16")


def test_depth_anything_v3_mesh():
    _, rec = _wrapper("scene_from_views_depth_anything_v3", "SceneFromViewsDepthAnythingV3")
    rec.filter_depth = False
    poses = [_pose(), _pose(0.1, (0.3, 0, 0))]
    depth = np.stack([_plane_view(T)[0] for T in poses]).astype(np.float32)
    depth[0, 0, 0] = -1  # an invalid pixel, as filter_shadow_points() marks them
    K = np.array([[FOCAL, 0, W / 2], [0, FOCAL, H / 2], [0, 0, 1]])
    raw = SimpleNamespace(
        processed_images=np.full((2, H, W, 3), 100, np.uint8),
        depth=depth,
        extrinsics=np.stack([np.linalg.inv(T)[:3] for T in poses]),
        intrinsics=np.stack([K, K]),
        conf=None,
    )
    images = [np.zeros((H, W, 3), np.uint8)] * 2
    cloud = rec.postprocess_results(raw, images, images)
    mesh = rec.postprocess_results(raw, images, images, as_pointcloud=False)
    assert cloud.global_mesh is None and mesh.global_point_cloud is None
    assert len(mesh.global_mesh.faces) == 2 * 4 * (H - 1) * (W - 1) - 2  # one triangle, two sides
    used = mesh.global_mesh.vertices[np.unique(mesh.global_mesh.faces)]
    np.testing.assert_allclose(used @ np.array([0.1, -0.2, -1.0]), -3.0, atol=1e-4)  # on the plane
    np.testing.assert_allclose(
        np.sort(used, axis=0), np.sort(cloud.global_point_cloud.vertices, axis=0), atol=1e-4
    )


# ---------------------------------------------------------------------------
# VGGT: masks and rejected views
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module, cls",
    [
        ("scene_from_views_vggt", "SceneFromViewsVggt"),
        ("scene_from_views_vggt_robust", "SceneFromViewsVggtRobust"),
    ],
)
def test_vggt_background_masks(module, cls):
    """The images are in [0, 1], the thresholds of the masks on a [0, 255] scale."""
    _, rec = _wrapper(module, cls)
    image = np.full((H, W, 3), 0.5, np.float32)
    image[:10], image[-5:] = 0.0, 1.0
    raw = {
        "predictions": {
            "images": image.transpose(2, 0, 1)[None],
            "world_points_from_depth": _plane_view(np.eye(4))[1][None],
            "depth_conf": np.random.default_rng(0).uniform(1, 2, (1, H, W)),
            "depth": _plane_view(np.eye(4))[0][None, ..., None],
            "extrinsic": np.eye(4)[None, :3],
            "intrinsic": np.eye(3)[None],
        },
        "conf_thres": 0.0,
        "prediction_mode": "Depthmap and Camera Branch",
        "mask_black_bg": False,
        "mask_white_bg": False,
        "mask_sky": False,
    }

    def points(**masks):
        result = rec.postprocess_results({**raw, **masks}, [image], torch.zeros(1, 3, H, W))
        return len(result.global_point_cloud.vertices)

    everything = points()
    assert everything >= H * W - 1
    assert abs(points(mask_black_bg=True) - (everything - 10 * W)) <= 1
    assert abs(points(mask_white_bg=True) - (everything - 5 * W)) <= 1
    with pytest.warns(UserWarning, match="mask_sky is not implemented"):
        points(mask_sky=True)


class _FakeRobustVggt(torch.nn.Module):
    """VGGT-Robust's model: the tokens of a view depend on whether its image is dark or bright."""

    def __init__(self):
        super().__init__()
        attn = lambda: SimpleNamespace(q_norm=torch.nn.Identity(), k_norm=torch.nn.Identity())
        blocks = [SimpleNamespace(attn=attn()) for _ in range(24)]
        self.aggregator = _Aggregator(blocks)
        self.views = []  # number of views of each pass
        self.camera_head = self._cameras
        self.depth_head = lambda tokens, images, patch_start_idx: self._depth(images)
        self.point_head = self.track_head = None

    def forward(self, images):
        return ("a tuple, as the real forward()",)

    def _cameras(self, tokens):
        S = tokens[0].shape[1]
        self.views.append(S)
        pose_enc = torch.zeros(1, S, 9)
        pose_enc[..., 6], pose_enc[..., 7:9] = 1.0, 1.0
        return [pose_enc]

    @staticmethod
    def _depth(images):
        _, S, _, h, w = images.shape
        return torch.ones(1, S, h, w, 1), torch.ones(1, S, h, w)


class _Aggregator:
    patch_size = 14

    def __init__(self, blocks):
        self.global_blocks = blocks

    def __call__(self, images):
        _, S, _, h, w = images.shape
        n = 1 + (h // 14) * (w // 14)  # tokens of a view, with one special token
        bright = (images.mean(dim=(0, 2, 3, 4)) > 0.5).long()
        tokens = 10 * torch.nn.functional.one_hot(bright, 8).float()[None, :, None].expand(
            1, S, n, 8
        )
        attn = self.global_blocks[23].attn
        attn.q_norm(tokens.reshape(1, 1, S * n, 8)), attn.k_norm(tokens.reshape(1, 1, S * n, 8))
        tokens = torch.cat([torch.zeros(1, S, n, 1024), tokens], dim=-1)
        return [tokens] * 24, 1


def test_vggt_robust_rejects_a_view():
    _, rec = _wrapper("scene_from_views_vggt_robust", "SceneFromViewsVggtRobust")
    rec.device, rec.autocast_dtype, rec.input_dtype = torch.device("cpu"), None, torch.float32
    rec.attn_a = rec.cos_a = rec.rej_thresh = 0.5
    rec.conf_thres, rec.prediction_mode = 0.0, "Depthmap and Camera Branch"
    rec.mask_black_bg = rec.mask_white_bg = rec.mask_sky = False
    rec.use_most_central_as_reference = rec.use_anchor_relative_score = False
    rec.target_size, rec._temp_dirs, rec.model = 28, [], _FakeRobustVggt()
    images = [np.full((28, 28, 3), v, np.uint8) for v in (20, 30, 240, 40)]
    result = rec.reconstruct(images)
    assert rec.model.views == [4, 3]  # the second pass runs without the rejected view
    assert result.rejected_indices == [2] and result.survivor_indices == [0, 1, 3]
    assert len(result.camera_poses) == len(result.processed_images) == 3
    assert rec.create_session().add_views(images) == [0, 1, 3]


class _SessionReconstructor(SceneFromViewsBase):
    """View v (its id is the value of the image) has the pose x = v. Views in `reject` are dropped."""

    def __init__(self, reject=()):
        super().__init__()
        self.reject, self.fail = set(reject), False

    def reconstruct(self, images, as_pointcloud=True, **kwargs):
        if self.fail:
            raise RuntimeError("out of memory")
        ids = [int(img[0, 0, 0]) for img in images]
        kept = [i for i, v in enumerate(ids) if v not in self.reject]
        result = SceneFromViewsResult(
            global_point_cloud=trimesh.PointCloud(np.zeros((1, 3))),
            camera_poses=[_pose(0.0, (ids[i], 0, 0)) for i in kept],
            processed_images=[images[i] for i in kept],
            depth_predictions=[np.ones((H, W)) for _ in kept],
        )
        if self.reject:
            result.survivor_indices = kept
        return result


def _images(*values):
    return [np.full((H, W, 3), v, np.uint8) for v in values]


@pytest.mark.parametrize("mode", ["incremental", "streaming"])
def test_session_with_rejected_views(mode):
    rec = _SessionReconstructor(reject={2})
    session = rec.create_session(
        mode=mode, **({"window": 2, "keep_dense": False} if mode == "streaming" else {})
    )
    assert session.add_views(_images(0, 1)) == [0, 1]
    assert session.add_views(_images(2, 3)) == [3]
    assert session.add_views(_images(4)) == [4]
    assert session.add_views(_images(5)) == [5]
    result = session.result()
    assert result.view_ids == [0, 1, 3, 4, 5]
    np.testing.assert_allclose([p[0, 3] for p in result.camera_poses], [0, 1, 3, 4, 5], atol=1e-9)


def test_session_view_rejected_later_keeps_its_estimate():
    rec = _SessionReconstructor()
    session = rec.create_session()
    session.add_views(_images(0, 1, 2))
    rec.reject = {1}
    assert session.add_views(_images(3)) == [3]
    result = session.result()
    assert result.view_ids == [0, 1, 2, 3] and result.updated_view_ids == [0, 2, 3]


def test_session_failed_update_can_be_retried():
    rec = _SessionReconstructor()
    session = rec.create_session()
    session.add_views(_images(0, 1))
    rec.fail = True
    with pytest.raises(RuntimeError, match="out of memory"):
        session.add_views(_images(2))
    assert session.view_ids == [0, 1]
    rec.fail = False
    assert session.add_views(_images(2)) == [2]
    assert session.add_views(_images(3), view_ids=[3]) == [3]

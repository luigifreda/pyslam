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

Tests for the scene_from_views evaluation: the pairwise pose metrics, the point-cloud metrics, and
evaluate_scene_from_views() end to end with a fake reconstructor that answers in a random
similarity gauge (as a feed-forward model does), so a perfect estimate must score zero errors.
No dataset or network weights are needed.
"""

import numpy as np
import pytest

pytest.importorskip("open3d")
pytest.importorskip("evo")
pytest.importorskip("trimesh")
pytest.importorskip("torch")

from pyslam.evaluation.scene_from_views.scene_from_views_evaluation_manager import (  # noqa: E402
    SceneFromViewsEvaluationManager,
    _frame_set_label,
    expand_frame_sets,
)
from pyslam.evaluation.scene_from_views.scene_from_views_evaluator import (  # noqa: E402
    EvaluationFrames,
    _oom_requested_gb,
    evaluate_scene_from_views,
    select_frame_ids,
)
from pyslam.scene_from_views.scene_from_views_base import (  # noqa: E402
    SceneFromViewsBase,
    SceneFromViewsResult,
)
from pyslam.scene_from_views.scene_from_views_session import (  # noqa: E402
    point_cloud_from_depth,
    transform_pose,
)
from pyslam.utilities.evaluation import (  # noqa: E402
    evaluate_relative_poses,
    pose_auc,
    relative_pose_errors,
)
from pyslam.utilities.evaluation_pointcloud import (  # noqa: E402
    align_point_clouds_icp,
    crop_to_bounds,
    point_cloud_metrics,
    transform_points,
)
from pyslam.utilities.torch import (  # noqa: E402
    floating_tensors_to,
    resolve_inference_precision,
)

H, W, F = 12, 16, 10.0
K_TRUE = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
NUM_VIEWS = 6


def _rot(rx, ry, rz):
    def axis(a, i, j):
        R = np.eye(3)
        R[i, i] = R[j, j] = np.cos(a)
        R[i, j], R[j, i] = -np.sin(a), np.sin(a)
        return R

    return axis(rz, 0, 1) @ axis(ry, 2, 0) @ axis(rx, 1, 2)


def _true_pose(v):
    T = np.eye(4)
    T[:3, :3] = _rot(0.05 * v, 0.1 * v, 0.02 * v)
    T[:3, 3] = [0.3 * v, 0.05 * v * v, 0.1 * v]
    return T


def _true_depth(v):
    yy, xx = np.mgrid[0:H, 0:W]
    return 2.0 + 0.1 * v + 0.05 * np.sin(xx + v) + 0.03 * np.cos(yy)


def _image(v):
    return np.full((H, W, 3), 10 + v, dtype=np.uint8)


def _view_of(img):
    return int(np.asarray(img).reshape(-1)[0]) - 10


def _random_sim3(rng):
    return float(rng.uniform(0.5, 2.0)), _rot(*rng.uniform(-np.pi, np.pi, 3)), rng.uniform(-3, 3, 3)


def _sim3_matrix(s, R, t):
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = t
    return T


def _plane_grid(n=30, spacing=0.01):
    xx, yy = np.meshgrid(np.arange(n) * spacing, np.arange(n) * spacing)
    return np.column_stack([xx.ravel(), yy.ravel(), np.zeros(n * n)])


# ---------------------------------------------------------------------------
# Pairwise pose metrics
# ---------------------------------------------------------------------------


def test_relative_pose_errors_do_not_depend_on_the_gauge():
    rng = np.random.default_rng(0)
    gt = np.array([_true_pose(v) for v in range(NUM_VIEWS)])
    s, R, t = _random_sim3(rng)
    est = np.array([transform_pose(T, s, R, t) for T in gt])
    r_err, t_err = relative_pose_errors(est, gt)
    assert len(r_err) == NUM_VIEWS * (NUM_VIEWS - 1) // 2
    np.testing.assert_allclose(r_err, 0.0, atol=1e-5)
    np.testing.assert_allclose(t_err, 0.0, atol=1e-5)
    stats = evaluate_relative_poses(est, gt)
    assert stats["AUC@30"] == pytest.approx(1.0)
    assert stats["RRA@5"] == stats["RTA@5"] == 1.0


def test_relative_rotation_error_of_a_rotated_view():
    gt = np.array([_true_pose(v) for v in range(3)])
    est = gt.copy()
    est[2, :3, :3] = est[2, :3, :3] @ _rot(0, 0, np.radians(10.0))  # rotate view 2 about its z
    r_err, _ = relative_pose_errors(est, gt)
    # pairs (0,1), (0,2), (1,2): only the pairs with view 2 are off, by 10 degrees
    np.testing.assert_allclose(r_err, [0.0, 10.0, 10.0], atol=1e-6)


def test_translation_direction_error_and_sign_ambiguity():
    gt = np.array([np.eye(4), np.eye(4)])
    gt[1, :3, 3] = [1.0, 0.0, 0.0]
    est = gt.copy()
    est[1, :3, 3] = [-2.0, 0.0, 0.0]  # opposite baseline
    _, t_err = relative_pose_errors(est, gt, ambiguity=False)
    assert t_err[0] == pytest.approx(180.0)
    _, t_err = relative_pose_errors(est, gt, ambiguity=True)
    assert t_err[0] == pytest.approx(0.0)
    est[1, :3, 3] = [1.0, 1.0, 0.0]  # 45 degrees off
    _, t_err = relative_pose_errors(est, gt)
    assert t_err[0] == pytest.approx(45.0)


def test_pose_auc():
    assert pose_auc([0.0, 0.0], [0.0, 0.0]) == pytest.approx(1.0)
    # a 10-degree error passes the thresholds 11..30: 20 of 30
    assert pose_auc([10.0], [0.0], max_threshold=30) == pytest.approx(20.0 / 30.0)
    assert pose_auc([0.0], [np.nan]) == 0.0  # an undefined direction fails
    assert pose_auc([45.0], [0.0]) == 0.0


# ---------------------------------------------------------------------------
# Point-cloud metrics
# ---------------------------------------------------------------------------


def test_point_cloud_metrics_of_identical_clouds():
    points = _plane_grid()
    stats = point_cloud_metrics(points, points, thresholds=(0.02,))
    assert stats["chamfer"] == pytest.approx(0.0)
    assert stats["fscore@2cm"] == pytest.approx(1.0)


def test_point_cloud_metrics_of_an_offset_cloud():
    gt = _plane_grid()
    est = gt + np.array([0.0, 0.0, 0.005])  # every point 5 mm off the ground-truth plane
    stats = point_cloud_metrics(est, gt, thresholds=(0.004, 0.02))
    assert stats["accuracy_mean"] == pytest.approx(0.005)
    assert stats["completeness_mean"] == pytest.approx(0.005)
    assert stats["chamfer"] == pytest.approx(0.005)
    assert stats["fscore@0.4cm"] == 0.0
    assert stats["fscore@2cm"] == pytest.approx(1.0)


def test_point_cloud_metrics_of_a_partial_cloud():
    gt = _plane_grid()
    est = gt[gt[:, 0] < 0.145]  # left half only: accurate, but incomplete
    stats = point_cloud_metrics(est, gt, thresholds=(0.02,))
    assert stats["accuracy_mean"] == pytest.approx(0.0)
    assert stats["completeness_mean"] > 0.03
    assert stats["precision@2cm"] == pytest.approx(1.0)
    assert stats["recall@2cm"] < 0.7


def test_point_cloud_metrics_of_an_empty_cloud():
    stats = point_cloud_metrics(np.zeros((0, 3)), _plane_grid(), thresholds=(0.02,))
    assert np.isnan(stats["chamfer"])
    assert stats["fscore@2cm"] == 0.0


def test_icp_recovers_a_small_misalignment():
    rng = np.random.default_rng(1)
    gt = rng.uniform(-0.5, 0.5, (2000, 3))
    T_off = _sim3_matrix(1.01, _rot(0.01, -0.02, 0.015), np.array([0.01, -0.005, 0.008]))
    est = transform_points(T_off, gt)
    T_icp, info = align_point_clouds_icp(est, gt, max_distance=0.1)
    np.testing.assert_allclose(transform_points(T_icp, est), gt, atol=1e-4)
    assert info["icp_fitness"] == pytest.approx(1.0)


def test_crop_to_bounds():
    reference = _plane_grid()
    points = np.array([[0.1, 0.1, 0.0], [0.1, 0.1, 0.05], [5.0, 0.0, 0.0]])
    cropped, mask = crop_to_bounds(points, reference, margin=0.1)
    assert mask.tolist() == [True, True, False]
    assert len(cropped) == 2


# ---------------------------------------------------------------------------
# Frame sets
# ---------------------------------------------------------------------------


def test_frame_sets():
    assert select_frame_ids(10, 3, 5) == [10, 15, 20]
    frame_sets = expand_frame_sets(
        [{"start_frame_id": [0, 100], "num_frames": [2, 4], "stride": 10}]
    )
    assert [(fs["start_frame_id"], fs["num_frames"]) for fs in frame_sets] == [
        (0, 2),
        (0, 4),
        (100, 2),
        (100, 4),
    ]


def test_frame_sets_spread_evenly_up_to_an_end_frame():
    assert select_frame_ids(30, 5, end_frame_id=70) == [30, 40, 50, 60, 70]
    assert select_frame_ids(0, 3, end_frame_id=7) == [0, 4, 7]  # rounded
    with pytest.raises(ValueError):
        select_frame_ids(0, 5, end_frame_id=2)  # more frames than the range holds
    with pytest.raises(ValueError):
        select_frame_ids(0, 5, stride=1, end_frame_id=10)  # one of the two only
    frame_sets = expand_frame_sets(
        [{"start_frame_id": 30, "num_frames": [8, 16], "end_frame_id": 560}]
    )
    assert frame_sets == [
        {"start_frame_id": 30, "num_frames": 8, "end_frame_id": 560},
        {"start_frame_id": 30, "num_frames": 16, "end_frame_id": 560},
    ]
    assert _frame_set_label(frame_sets[0]) == "start30_n8_end560"
    assert _frame_set_label({"start_frame_id": 0, "num_frames": 4, "stride": 10}) == (
        "start0_n4_stride10"
    )
    assert select_frame_ids(**frame_sets[1])[-1] == 560


# ---------------------------------------------------------------------------
# precision modes and GPU memory report
# ---------------------------------------------------------------------------


def test_inference_precision_modes_on_cpu():
    import torch

    assert resolve_inference_precision("amp", "cpu") == (torch.float32, None)
    assert resolve_inference_precision("fp32", "cpu") == (torch.float32, None)
    assert resolve_inference_precision("bf16", "cpu") == (torch.bfloat16, None)
    with pytest.raises(ValueError):
        resolve_inference_precision("fp16", "cpu")
    with pytest.raises(ValueError):
        resolve_inference_precision("int8", "cpu")


def test_floating_tensors_to_casts_nested_floating_tensors_only():
    import torch

    data = {
        "a": torch.ones(2, dtype=torch.bfloat16),
        "b": [torch.zeros(1, dtype=torch.float16), (torch.arange(3),)],
        "c": "text",
    }
    out = floating_tensors_to(data, torch.float32)
    assert out["a"].dtype == torch.float32 and out["b"][0].dtype == torch.float32
    assert out["b"][1][0].dtype == torch.int64 and out["c"] == "text"


def test_oom_requested_size():
    msg = "CUDA out of memory. Tried to allocate 1.50 GiB. GPU 0 has a total capacity of 11.6 GiB"
    assert _oom_requested_gb(msg) == pytest.approx(1.5)
    assert _oom_requested_gb("Tried to allocate 512.00 MiB") == pytest.approx(0.5)
    assert _oom_requested_gb("some other error") is None


def test_gpu_report(tmp_path):
    import json

    def record(method, n, status, peak=None, dataset="d"):
        r = {
            "dataset": dataset,
            "frame_set": f"start0_n{n}_end100",
            "method": method,
            "method_label": method,
            "frame_ids": list(range(n)),
            "status": status,
            "gpu_name": "Test GPU",
            "gpu_compute_capability": "8.6",
            "gpu_total_memory_gb": 12.0,
            "gpu_free_memory_at_start_gb": 9.5,
            "gpu_model_memory_gb": 2.0,
            "reconstruction_time_s": 1.0,
        }
        if peak is not None:
            r.update(gpu_process_peak_gb=peak, gpu_peak_reserved_gb=peak - 0.5)
        return r

    records = [
        record("A", 8, "ok", 4.0),
        record("A", 8, "ok", 4.5, dataset="e"),
        record("A", 16, "ok", 7.0),
        record("A", 32, "oom", 9.0),
        record("B", 8, "oom", 9.4),
    ]
    for k, r in enumerate(records):
        folder = tmp_path / f"job{k}"
        folder.mkdir()
        (folder / "metrics.json").write_text(json.dumps(r))
    manager = SceneFromViewsEvaluationManager.__new__(SceneFromViewsEvaluationManager)
    manager.output_path = str(tmp_path)
    gpu = manager.create_gpu_report(manager.collect_metrics()).set_index(
        ["method_label", "num_views"]
    )
    assert gpu.loc[("A", 8), "gpu_process_peak_gb"] == pytest.approx(4.5)  # worst over the runs
    assert gpu.loc[("A", 8), "ok"] == 2 and gpu.loc[("A", 8), "fits"] == "yes"
    assert gpu.loc[("A", 32), "fits"] == "no (out of memory)"
    assert gpu.loc[("A", 32), "needs_more_than_gb"] == pytest.approx(9.5)
    assert gpu.loc[("B", 8), "fits"] == "no (out of memory)"
    report = (tmp_path / "report_gpu.md").read_text()
    assert "Test GPU" in report and "max_num_views" in report
    assert (tmp_path / "plots" / "gpu_memory.png").exists()


# ---------------------------------------------------------------------------
# evaluate_scene_from_views() end to end
# ---------------------------------------------------------------------------


class _FakeReconstructor(SceneFromViewsBase):
    """reconstruct() returns the true poses and depths of the views, moved by a new random
    similarity at each run (and scaled), with the fused cloud of the views."""

    def __init__(self, seed=0, drop_view=None):
        super().__init__()
        self.rng = np.random.default_rng(seed)
        self.drop_view = drop_view  # a view left out of the result, as VGGT_ROBUST may do

    def reconstruct(self, images, as_pointcloud=True, **kwargs):
        import trimesh

        views = [_view_of(img) for img in images]
        survivors = [k for k, v in enumerate(views) if v != self.drop_view]
        s, R, t = _random_sim3(self.rng)
        poses = [transform_pose(_true_pose(views[k]), s, R, t) for k in survivors]
        depths = [_true_depth(views[k]) * s for k in survivors]
        clouds = [point_cloud_from_depth(d, K_TRUE, T) for d, T in zip(depths, poses)]
        result = SceneFromViewsResult(
            global_point_cloud=trimesh.PointCloud(np.concatenate([pc.vertices for pc in clouds])),
            camera_poses=poses,
            processed_images=[np.asarray(images[k]) for k in survivors],
            depth_predictions=depths,
            point_clouds=clouds,
            intrinsics=[K_TRUE.copy() for _ in survivors],
            confidences=[np.ones((H, W)) for _ in survivors],
        )
        if self.drop_view is not None:
            result.survivor_indices = survivors
        return result


def _frames():
    gt_poses = np.array([_true_pose(v) for v in range(NUM_VIEWS)])
    gt_points = np.concatenate(
        [
            point_cloud_from_depth(_true_depth(v), K_TRUE, gt_poses[v]).vertices
            for v in range(NUM_VIEWS)
        ]
    )
    return EvaluationFrames(
        frame_ids=list(range(NUM_VIEWS)),
        timestamps=np.arange(NUM_VIEWS, dtype=float),
        images=[_image(v) for v in range(NUM_VIEWS)],
        gt_poses=gt_poses,
        gt_points=np.asarray(gt_points),
        K=K_TRUE,
    )


kMetricParams = {"voxel_size": 0.0, "save_plots": False}


def _assert_perfect(metrics, prefix=""):
    assert metrics[f"{prefix}ate_rmse"] == pytest.approx(0.0, abs=1e-6)
    assert metrics[f"{prefix}rot_err_median"] == pytest.approx(0.0, abs=1e-4)
    assert metrics[f"{prefix}AUC@30"] == pytest.approx(1.0)


def test_evaluate_one_shot_perfect_reconstruction():
    metrics = evaluate_scene_from_views(
        _FakeReconstructor(seed=2), _frames(), metric_params=kMetricParams
    )
    assert metrics["num_views"] == metrics["num_views_estimated"] == NUM_VIEWS
    _assert_perfect(metrics)
    assert metrics["chamfer"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["fscore@2cm"] == pytest.approx(1.0)
    assert metrics["icp_chamfer"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["reconstruction_time_s"] >= 0.0


def test_evaluate_scores_only_the_views_a_method_keeps():
    metrics = evaluate_scene_from_views(
        _FakeReconstructor(seed=3, drop_view=2), _frames(), metric_params=kMetricParams
    )
    assert metrics["num_views_estimated"] == NUM_VIEWS - 1
    _assert_perfect(metrics)


@pytest.mark.parametrize("mode", ["incremental", "streaming"])
def test_evaluate_session_scores_final_and_online_poses(mode):
    metrics = evaluate_scene_from_views(
        _FakeReconstructor(seed=4),
        _frames(),
        mode=mode,
        views_per_update=2,
        metric_params=kMetricParams,
    )
    assert metrics["num_views_estimated"] == NUM_VIEWS
    _assert_perfect(metrics)
    _assert_perfect(metrics, prefix="online_")
    assert metrics["chamfer"] == pytest.approx(0.0, abs=1e-5)
    assert metrics["update_time_max_s"] >= metrics["update_time_mean_s"]

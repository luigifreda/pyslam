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

Evaluation of one scene_from_views method on one set of frames of a dataset with ground truth.

- load_evaluation_frames(): images, ground-truth poses and a ground-truth point cloud (from the
  ground-truth depth), through the pyslam dataset and ground-truth loaders
- evaluate_scene_from_views(): run a reconstructor (one-shot or as a session) and score
    - the camera poses: ATE RMSE after Sim(3) alignment (evo), pairwise relative-pose errors and
      AUC; for sessions also the poses each view got on arrival
    - the point cloud: accuracy, completeness, Chamfer distance, F-scores, after the trajectory
      alignment and optionally after an ICP refinement
- run as a module, it runs one job (written by SceneFromViewsEvaluationManager) and writes its
  metrics.json:
    $ python -m pyslam.evaluation.scene_from_views.scene_from_views_evaluator --job <job.json>
"""

import argparse
import json
import os
import re
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

kScriptFolder = os.path.dirname(os.path.realpath(__file__))
kRootFolder = os.path.abspath(os.path.join(kScriptFolder, "../../.."))

kDatasetKey = "SCENE_FROM_VIEWS_EVALUATION_DATASET"  # config.yaml-like key of the dataset block

# Default metric parameters (a job's "metrics" entries override them)
kDefaultMetricParams = {
    "gt_max_depth": 4.0,  # [m] ground-truth depth beyond this is not used (Kinect noise)
    "gt_min_depth": 0.1,  # [m]
    "voxel_size": 0.01,  # [m] both clouds are downsampled to this voxel size before scoring
    "fscore_thresholds": [0.02, 0.05],  # [m]
    "crop_margin": 0.1,  # [m] estimated points outside the GT box + margin are dropped (None: keep)
    "icp_max_distance": 0.05,  # [m] ICP refinement after the trajectory alignment (None: skip)
    "max_align_dt": 0.1,  # [s] max time gap between a frame and the ground-truth samples
    "save_plots": True,  # save the evo trajectory plots
    "save_point_clouds": False,  # save the aligned estimated and ground-truth clouds (.ply)
}


@dataclass
class EvaluationFrames:
    """Frames of a dataset prepared for the evaluation (all lists aligned)."""

    frame_ids: List[int]
    timestamps: np.ndarray  # (N,)
    images: List[np.ndarray]  # BGR, undistorted
    gt_poses: np.ndarray  # (N, 4, 4) camera-to-world, interpolated at the frame timestamps
    gt_points: Optional[np.ndarray]  # (M, 3) world frame, None without ground-truth depth
    K: np.ndarray  # (3, 3) intrinsics of the (undistorted) images


def select_frame_ids(start_frame_id, num_frames, stride=None, end_frame_id=None):
    """num_frames frame ids from start_frame_id: every stride frames, or, with end_frame_id
    instead of stride, spread evenly over [start_frame_id, end_frame_id] (the same part of the
    sequence whatever num_frames, so that only the density of the views changes)."""
    if (stride is None) == (end_frame_id is None):
        raise ValueError("give either stride or end_frame_id")
    num_frames = int(num_frames)
    if stride is not None:
        return [int(start_frame_id) + k * int(stride) for k in range(num_frames)]
    ids = np.round(np.linspace(int(start_frame_id), int(end_frame_id), num_frames)).astype(int)
    if len(np.unique(ids)) != num_frames:
        raise ValueError(f"{num_frames} frames do not fit in [{start_frame_id}, {end_frame_id}]")
    return [int(i) for i in ids]


class GpuMemoryMonitor:
    """
    Device memory measured by the driver (NVML), sampled in a background thread: the memory of
    this process (CUDA context, PyTorch's cached blocks, and what other libraries allocate outside
    PyTorch), and the memory used on the device by all processes. PyTorch's own counters
    (max_memory_allocated/reserved) miss the CUDA context and the non-PyTorch allocations, which
    count too when a model must fit on a given GPU.
    The device is the first visible one (CUDA_VISIBLE_DEVICES, if it gives a single index).
    """

    def __init__(self, period_s: float = 0.02):
        import pynvml

        self._nvml = pynvml
        pynvml.nvmlInit()
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        index = int(visible) if visible.isdigit() else 0
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        self._pid = os.getpid()
        self._period_s = period_s
        info = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
        self.total_bytes = int(info.total)
        self.used_at_start_bytes = int(info.used)  # by the other processes (before our context)
        self.process_peak_bytes = 0
        self.device_peak_bytes = int(info.used)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _process_bytes(self) -> int:
        procs = self._nvml.nvmlDeviceGetComputeRunningProcesses(self._handle)
        return sum(int(p.usedGpuMemory or 0) for p in procs if p.pid == self._pid)

    def _sample(self):
        try:
            self.process_peak_bytes = max(self.process_peak_bytes, self._process_bytes())
            used = int(self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used)
            self.device_peak_bytes = max(self.device_peak_bytes, used)
        except self._nvml.NVMLError:
            pass

    def _run(self):
        while not self._stop.wait(self._period_s):
            self._sample()

    def stop(self) -> dict:
        """Stop sampling; the measurements in GiB (2**30 bytes). If the process memory is not reported (some
        drivers do not), it is estimated from the device memory over the start level."""
        self._stop.set()
        self._thread.join()
        self._sample()
        process_peak = self.process_peak_bytes
        estimated = process_peak == 0
        if estimated:
            process_peak = max(0, self.device_peak_bytes - self.used_at_start_bytes)
        try:
            self._nvml.nvmlShutdown()
        except self._nvml.NVMLError:
            pass
        gb = 1024.0**3
        return {
            "gpu_total_memory_gb": self.total_bytes / gb,
            "gpu_used_by_others_at_start_gb": self.used_at_start_bytes / gb,
            "gpu_free_memory_at_start_gb": (self.total_bytes - self.used_at_start_bytes) / gb,
            "gpu_process_peak_gb": process_peak / gb,
            "gpu_process_peak_estimated": estimated,
        }


def _gpu_description() -> dict:
    """Name, compute capability and software versions of the first visible GPU."""
    import torch

    props = torch.cuda.get_device_properties(0)
    return {
        "gpu_name": props.name,
        "gpu_compute_capability": f"{props.major}.{props.minor}",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def _oom_requested_gb(message: str) -> Optional[float]:
    """The size of the allocation that failed, from a PyTorch out-of-memory message."""
    m = re.search(r"Tried to allocate ([0-9.]+) (B|KiB|MiB|GiB|TiB)", message)
    if m is None:
        return None
    scale = {"B": 1024.0**-3, "KiB": 1024.0**-2, "MiB": 1024.0**-1, "GiB": 1.0, "TiB": 1024.0}
    return float(m.group(1)) * scale[m.group(2)]


def make_dataset_config(dataset_settings: dict):
    """A pyslam Config whose dataset and camera settings come from dataset_settings, a block
    with the format of the dataset blocks of config.yaml (type, sensor_type, base_path, name,
    settings, ...). The rest (lib paths, system settings) comes from config.yaml."""
    from pyslam.config import Config

    config = Config()
    config.config["DATASET"]["type"] = kDatasetKey
    config.config[kDatasetKey] = dict(dataset_settings)
    config.get_dataset_settings()
    config.get_general_system_settings()
    # reset the cached camera properties (K, DistCoef, depth factor, ...) to the new settings
    config.from_json(
        {"dataset_settings": config.dataset_settings, "cam_settings": config.cam_settings}
    )
    return config


def load_evaluation_frames(
    config,
    frame_ids,
    gt_max_depth=kDefaultMetricParams["gt_max_depth"],
    gt_min_depth=kDefaultMetricParams["gt_min_depth"],
    voxel_size=kDefaultMetricParams["voxel_size"],
    max_align_dt=kDefaultMetricParams["max_align_dt"],
) -> EvaluationFrames:
    """
    Read the frames frame_ids of the dataset of config, with their ground-truth poses and (if the
    dataset has depth, sensor_type rgbd) a ground-truth point cloud. Frames without a ground-truth
    pose within max_align_dt are dropped. Distorted images (and depth maps) are undistorted, so
    the methods and the ground truth both see a pinhole camera with the intrinsics K.
    """
    import cv2

    from pyslam.io.dataset_factory import dataset_factory
    from pyslam.io.ground_truth import groundtruth_factory
    from pyslam.slam import camera_from_config
    from pyslam.utilities.depth import depth2pointcloud
    from pyslam.utilities.evaluation_pointcloud import transform_points, voxel_downsample
    from pyslam.utilities.geom_trajectory import find_poses_associations
    from pyslam.utilities.logging import Printer

    camera = camera_from_config(config)
    if type(camera).__name__ != "PinholeCamera":
        raise ValueError(f"only pinhole cameras are supported, got {type(camera).__name__}")
    K = np.array(camera.K, dtype=np.float64)
    D = np.array(camera.D, dtype=np.float64).ravel()
    depth_factor = float(camera.depth_factor)
    undistort_maps = None
    if np.linalg.norm(D) > 1e-10:
        size = (int(camera.width), int(camera.height))
        undistort_maps = cv2.initUndistortRectifyMap(K, D, None, K, size, cv2.CV_32FC1)

    dataset = dataset_factory(config)
    groundtruth = groundtruth_factory(config.dataset_settings, cam_settings=config.cam_settings)
    try:
        images, depths, timestamps = [], [], []
        for frame_id in frame_ids:
            image = dataset.getImageColor(frame_id)
            if image is None:
                raise ValueError(f"cannot read frame {frame_id} of dataset {dataset.name}")
            depth = dataset.getDepth(frame_id)
            timestamps.append(dataset.getTimestamp())
            if undistort_maps is not None:
                image = cv2.remap(image, *undistort_maps, cv2.INTER_LINEAR)
                if depth is not None:
                    depth = cv2.remap(depth, *undistort_maps, cv2.INTER_NEAREST)
            images.append(image)
            depths.append(depth)
    finally:
        dataset.close()

    _, gt_poses_all, gt_timestamps = groundtruth.getFull6dTrajectory()
    # the indices of the frames ride along in place of estimated poses: we only need the
    # interpolated ground-truth pose of each frame here
    assoc_timestamps, assoc_indices, assoc_gt_poses = find_poses_associations(
        np.array(timestamps, dtype=np.float64),
        np.arange(len(frame_ids)),
        gt_timestamps,
        gt_poses_all,
        max_align_dt=max_align_dt,
        verbose=False,
    )
    keep = [int(i) for i in assoc_indices]
    if len(keep) < len(frame_ids):
        dropped = [frame_ids[i] for i in range(len(frame_ids)) if i not in set(keep)]
        Printer.orange(f"[load_evaluation_frames] no ground-truth pose for frames {dropped}")
    if len(keep) < 2:
        raise ValueError("fewer than 2 frames have a ground-truth pose")

    gt_points = None
    if all(depths[i] is not None for i in keep):
        clouds = []
        for i, T_wc in zip(keep, assoc_gt_poses):
            depth_m = depths[i].astype(np.float32) * depth_factor
            pc = depth2pointcloud(
                depth_m,
                images[i],
                K[0, 0],
                K[1, 1],
                K[0, 2],
                K[1, 2],
                max_depth=gt_max_depth,
                min_depth=gt_min_depth,
            )
            clouds.append(voxel_downsample(transform_points(T_wc, pc.points), voxel_size))
        gt_points = voxel_downsample(np.concatenate(clouds), voxel_size)
    else:
        Printer.orange("[load_evaluation_frames] no ground-truth depth: skipping 3D metrics")

    return EvaluationFrames(
        frame_ids=[frame_ids[i] for i in keep],
        timestamps=np.asarray(assoc_timestamps, dtype=np.float64),
        images=[images[i] for i in keep],
        gt_poses=np.asarray(assoc_gt_poses, dtype=np.float64),
        gt_points=gt_points,
        K=K,
    )


def _estimated_view_indices(result, num_views):
    """Indices (into the input views) of the views that result estimates, aligned with
    result.camera_poses: some methods drop views (e.g. VGGT_ROBUST rejects outliers)."""
    for attr in ("survivor_indices", "view_ids"):
        indices = getattr(result, attr, None)
        if indices is not None and len(indices) == len(result.camera_poses):
            return [int(i) for i in indices]
    if len(result.camera_poses) != num_views:
        raise ValueError(
            f"{len(result.camera_poses)} camera poses for {num_views} views and no view indices"
        )
    return list(range(num_views))


def _pose_metrics(poses_est, poses_gt, plot_dir, label, save_plots):
    from pyslam.utilities.evaluation import evaluate_evo, evaluate_relative_poses

    ape_stats, T_gt_est = evaluate_evo(
        poses_est=[np.array(p) for p in poses_est],  # copies: evo aligns the poses it is given
        poses_gt=[np.array(p) for p in poses_gt],
        is_monocular=True,  # Sim(3) alignment: the methods have an arbitrary scale
        plot_dir=plot_dir,
        label=label,
        save_metrics=plot_dir is not None,
        save_plot=save_plots and plot_dir is not None,
    )
    stats = {}
    if ape_stats is not None:
        stats.update({f"ate_{k}": float(v) for k, v in ape_stats.items()})
    stats.update(evaluate_relative_poses(poses_est, poses_gt))
    return stats, T_gt_est


def _run_reconstruction(
    reconstructor, images, mode, reconstruct_kwargs, session_kwargs, views_per_update
):
    """Returns (result, timing dict)."""
    timing = {}
    t0 = time.perf_counter()
    if mode == "one_shot":
        result = reconstructor.reconstruct(images=images, as_pointcloud=True, **reconstruct_kwargs)
    else:
        session = reconstructor.create_session(mode=mode, **session_kwargs)
        update_times = []
        step = max(1, int(views_per_update))
        for start in range(0, len(images), step):
            t_update = time.perf_counter()
            ids = list(range(start, min(start + step, len(images))))
            session.add_views([images[i] for i in ids], view_ids=ids)
            update_times.append(time.perf_counter() - t_update)
        result = session.result(as_pointcloud=True)
        timing["update_time_mean_s"] = float(np.mean(update_times))
        timing["update_time_max_s"] = float(np.max(update_times))
    timing["reconstruction_time_s"] = time.perf_counter() - t0
    return result, timing


def evaluate_scene_from_views(
    reconstructor,
    frames: EvaluationFrames,
    mode="one_shot",
    reconstruct_kwargs=None,
    session_kwargs=None,
    views_per_update=1,
    metric_params=None,
    output_dir=None,
):
    """
    Run reconstructor on frames.images and score its poses and point cloud against the ground
    truth of frames.

    mode: "one_shot" (reconstruct() on all the views) or a session mode ("incremental",
        "streaming"): views are added views_per_update at a time, and the poses at arrival are
        scored too (metrics prefixed with "online_").
    output_dir: where the evo plots, metrics and (optionally) clouds are saved (None: not saved)

    Returns a flat dict of metrics.
    """
    from pyslam.utilities.evaluation_pointcloud import (
        align_point_clouds_icp,
        crop_to_bounds,
        point_cloud_metrics,
        transform_points,
        voxel_downsample,
    )

    params = dict(kDefaultMetricParams)
    params.update(metric_params or {})
    plot_dir = os.path.join(output_dir, "plot") if output_dir is not None else None
    if plot_dir is not None:
        os.makedirs(plot_dir, exist_ok=True)

    result, metrics = _run_reconstruction(
        reconstructor,
        frames.images,
        mode,
        reconstruct_kwargs or {},
        session_kwargs or {},
        views_per_update,
    )
    metrics["num_views"] = len(frames.images)

    # -- poses ---------------------------------------------------------------
    indices = _estimated_view_indices(result, len(frames.images))
    valid = [k for k, pose in enumerate(result.camera_poses) if pose is not None]
    metrics["num_views_estimated"] = len(valid)
    if len(valid) < 2:
        hint = (
            " (a streaming session answers no view before its anchors are complete)"
            if mode == "streaming"
            else ""
        )
        raise RuntimeError(f"only {len(valid)} of {len(frames.images)} views estimated{hint}")
    poses_est = np.array([result.camera_poses[k] for k in valid], dtype=np.float64)
    poses_gt = frames.gt_poses[[indices[k] for k in valid]]
    pose_stats, T_gt_est = _pose_metrics(
        poses_est, poses_gt, plot_dir, "final", params["save_plots"]
    )
    metrics.update(pose_stats)
    if mode != "one_shot" and result.poses_at_arrival is not None:
        arrival = np.array([result.poses_at_arrival[k] for k in valid], dtype=np.float64)
        online_stats, _ = _pose_metrics(arrival, poses_gt, plot_dir, "online", params["save_plots"])
        metrics.update({f"online_{k}": v for k, v in online_stats.items()})

    # -- point cloud ---------------------------------------------------------
    if (
        frames.gt_points is not None
        and result.global_point_cloud is not None
        and T_gt_est is not None
    ):
        points_est = np.asarray(result.global_point_cloud.vertices, dtype=np.float64)
        metrics["num_points_est_raw"] = int(len(points_est))
        points_est = voxel_downsample(transform_points(T_gt_est, points_est), params["voxel_size"])
        if params["crop_margin"] is not None:
            points_est, mask = crop_to_bounds(points_est, frames.gt_points, params["crop_margin"])
            metrics["cropped_fraction"] = float(1.0 - np.mean(mask)) if len(mask) else 0.0
        thresholds = tuple(params["fscore_thresholds"])
        metrics.update(point_cloud_metrics(points_est, frames.gt_points, thresholds))
        if params["icp_max_distance"] is not None and len(points_est) > 0:
            T_icp, icp_info = align_point_clouds_icp(
                points_est, frames.gt_points, params["icp_max_distance"]
            )
            points_icp = transform_points(T_icp, points_est)
            icp_stats = point_cloud_metrics(points_icp, frames.gt_points, thresholds)
            metrics.update(
                {f"icp_{k}": v for k, v in icp_stats.items() if not k.startswith("num_")}
            )
            metrics.update(icp_info)
        if params["save_point_clouds"] and output_dir is not None:
            _save_point_clouds(output_dir, points_est, frames.gt_points)
    return metrics


def _save_point_clouds(output_dir, points_est, points_gt):
    import open3d as o3d

    from pyslam.utilities.evaluation_pointcloud import to_o3d_point_cloud

    o3d.io.write_point_cloud(
        os.path.join(output_dir, "cloud_est_aligned.ply"), to_o3d_point_cloud(points_est)
    )
    o3d.io.write_point_cloud(
        os.path.join(output_dir, "cloud_gt.ply"), to_o3d_point_cloud(points_gt)
    )


# ---------------------------------------------------------------------------
# One job, in its own process (see SceneFromViewsEvaluationManager)
# ---------------------------------------------------------------------------


def run_job(job: dict) -> dict:
    """
    Run one job and write <output_dir>/metrics.json. A job holds: dataset_settings (a dataset
    block of config.yaml), frame_ids, method (a SceneFromViewsType name), factory_kwargs,
    reconstruct_kwargs, mode, session_kwargs, views_per_update, metrics (metric params),
    output_dir, and labels copied into the metrics (dataset, frame_set, method_label).
    """
    output_dir = job["output_dir"]
    os.makedirs(output_dir, exist_ok=True)
    record = {k: job.get(k) for k in ("dataset", "frame_set", "method", "method_label", "mode")}
    record["frame_ids"] = job["frame_ids"]
    record["status"] = "failed"
    monitor = None
    try:
        config = make_dataset_config(job["dataset_settings"])  # sets the lib paths first
        params = dict(kDefaultMetricParams)
        params.update(job.get("metrics") or {})
        frames = load_evaluation_frames(
            config,
            job["frame_ids"],
            gt_max_depth=params["gt_max_depth"],
            gt_min_depth=params["gt_min_depth"],
            voxel_size=params["voxel_size"],
            max_align_dt=params["max_align_dt"],
        )
        record["frame_ids"] = frames.frame_ids

        import torch

        from pyslam.scene_from_views import SceneFromViewsType, scene_from_views_factory

        if torch.cuda.is_available():
            try:  # started before the CUDA context, to see what the other processes use
                monitor = GpuMemoryMonitor()
            except Exception as e:  # no pynvml or no NVML: PyTorch's counters only
                print(f"GPU memory monitor not available: {e}")
            record.update(_gpu_description())
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        reconstructor = scene_from_views_factory(
            scene_from_views_type=SceneFromViewsType.from_string(job["method"]),
            **(job.get("factory_kwargs") or {}),
        )
        record["model_load_time_s"] = time.perf_counter() - t0
        if torch.cuda.is_available():
            # mostly the weights (plus what a model keeps on the GPU between calls)
            record["gpu_model_memory_gb"] = torch.cuda.memory_allocated() / 1024**3
        metrics = evaluate_scene_from_views(
            reconstructor,
            frames,
            mode=job.get("mode", "one_shot"),
            reconstruct_kwargs=job.get("reconstruct_kwargs"),
            session_kwargs=job.get("session_kwargs"),
            views_per_update=job.get("views_per_update", 1),
            metric_params=params,
            output_dir=output_dir,
        )
        record.update(metrics)
        record["status"] = "ok"
    except Exception as e:
        is_oom = "out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError"
        record["status"] = "oom" if is_oom else "failed"
        record["error"] = f"{type(e).__name__}: {e}"
        if is_oom:
            record["gpu_oom_requested_gb"] = _oom_requested_gb(str(e))
        traceback.print_exc()
    # the peaks, also of the failed jobs: those of an out-of-memory job are what it
    # used before the allocation that failed, not the memory it needs
    if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
        torch = sys.modules["torch"]
        record["gpu_peak_memory_gb"] = torch.cuda.max_memory_allocated() / 1024**3
        record["gpu_peak_reserved_gb"] = torch.cuda.max_memory_reserved() / 1024**3
    if monitor is not None:
        record.update(monitor.stop())
    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=4)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run one scene_from_views evaluation job.")
    parser.add_argument("--job", required=True, help="Path of the job json file")
    args = parser.parse_args()
    with open(args.job, "r", encoding="utf-8") as f:
        job = json.load(f)
    record = run_job(job)
    print(json.dumps(record, indent=4))
    sys.exit(0 if record["status"] == "ok" else 1)

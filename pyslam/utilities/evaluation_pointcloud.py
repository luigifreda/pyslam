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

Metrics of an estimated point cloud against a ground-truth point cloud, both in the same frame
(the frame of the ground truth, after an alignment of the estimate):
- accuracy: distance from each estimated point to the nearest ground-truth point
- completeness: distance from each ground-truth point to the nearest estimated point
- Chamfer distance: mean of the mean accuracy and the mean completeness
- precision / recall / F-score at a distance threshold
"""

import numpy as np
import open3d as o3d


def to_o3d_point_cloud(points):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64).reshape(-1, 3))
    return pcd


def voxel_downsample(points, voxel_size):
    """(N, 3) points -> (M, 3) points, one per occupied voxel (their centroid). voxel_size <= 0
    returns the points unchanged."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if voxel_size is None or voxel_size <= 0 or len(points) == 0:
        return points
    return np.asarray(to_o3d_point_cloud(points).voxel_down_sample(voxel_size).points)


def transform_points(T, points):
    """Apply a 4x4 rigid or similarity transform to (N, 3) points."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return points @ T[:3, :3].T + T[:3, 3]


def crop_to_bounds(points, reference_points, margin):
    """Keep the points inside the axis-aligned bounding box of reference_points, grown by margin
    on every side. Returns (cropped points, boolean mask)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    lo = np.min(reference_points, axis=0) - margin
    hi = np.max(reference_points, axis=0) + margin
    mask = np.all((points >= lo) & (points <= hi), axis=1)
    return points[mask], mask


def align_point_clouds_icp(
    points_est, points_gt, max_distance, with_scaling=True, max_iterations=50
):
    """
    Refine the alignment of points_est to points_gt with point-to-point ICP, starting from the
    identity (align the estimate first, e.g. with the trajectory alignment).

    Returns (T, info): T is the 4x4 transform (a similarity if with_scaling) that maps points_est
    onto points_gt; info holds the ICP fitness and inlier RMSE.
    """
    reg = o3d.pipelines.registration
    result = reg.registration_icp(
        to_o3d_point_cloud(points_est),
        to_o3d_point_cloud(points_gt),
        max_distance,
        np.eye(4),
        reg.TransformationEstimationPointToPoint(with_scaling=with_scaling),
        reg.ICPConvergenceCriteria(max_iteration=max_iterations),
    )
    info = {"icp_fitness": float(result.fitness), "icp_inlier_rmse": float(result.inlier_rmse)}
    return np.asarray(result.transformation), info


def point_cloud_metrics(points_est, points_gt, thresholds=(0.02, 0.05)):
    """
    Accuracy, completeness, Chamfer distance and F-scores of points_est against points_gt, both
    (N, 3) in the same frame and units (distances in those units, e.g. meters).

    Returns a dict: num_points_est, num_points_gt, accuracy_mean/median,
    completeness_mean/median, chamfer, and precision@t, recall@t, fscore@t for each threshold t
    (the threshold is written in centimeters in the key, e.g. fscore@5cm for t = 0.05).
    """
    points_est = np.asarray(points_est, dtype=np.float64).reshape(-1, 3)
    points_gt = np.asarray(points_gt, dtype=np.float64).reshape(-1, 3)
    stats = {"num_points_est": int(len(points_est)), "num_points_gt": int(len(points_gt))}
    if len(points_est) == 0 or len(points_gt) == 0:
        for key in ("accuracy_mean", "accuracy_median", "completeness_mean"):
            stats[key] = float("nan")
        stats["completeness_median"] = stats["chamfer"] = float("nan")
        for t in thresholds:
            label = _threshold_label(t)
            stats[f"precision@{label}"] = stats[f"recall@{label}"] = stats[f"fscore@{label}"] = 0.0
        return stats

    pcd_est = to_o3d_point_cloud(points_est)
    pcd_gt = to_o3d_point_cloud(points_gt)
    dist_est_to_gt = np.asarray(pcd_est.compute_point_cloud_distance(pcd_gt))
    dist_gt_to_est = np.asarray(pcd_gt.compute_point_cloud_distance(pcd_est))

    stats["accuracy_mean"] = float(np.mean(dist_est_to_gt))
    stats["accuracy_median"] = float(np.median(dist_est_to_gt))
    stats["completeness_mean"] = float(np.mean(dist_gt_to_est))
    stats["completeness_median"] = float(np.median(dist_gt_to_est))
    stats["chamfer"] = 0.5 * (stats["accuracy_mean"] + stats["completeness_mean"])
    for t in thresholds:
        label = _threshold_label(t)
        precision = float(np.mean(dist_est_to_gt < t))
        recall = float(np.mean(dist_gt_to_est < t))
        fscore = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        stats[f"precision@{label}"] = precision
        stats[f"recall@{label}"] = recall
        stats[f"fscore@{label}"] = fscore
    return stats


def _threshold_label(t):
    return f"{100.0 * t:g}cm"

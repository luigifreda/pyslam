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
"""

import json
import os
import evo
import numpy as np

from evo.core import metrics, trajectory
from evo.core.metrics import PoseRelation, Unit
from evo.core.trajectory import PosePath3D, PoseTrajectory3D
from evo.tools import plot
from evo.tools.plot import PlotMode
from evo.tools.settings import SETTINGS
from matplotlib import pyplot as plt

from errno import EEXIST
import traceback

from .logging import Printer
from .geometry import poseRt


def mkdir_p(folder_path):
    # Creates a directory. equivalent to using mkdir -p on the command line
    try:
        os.makedirs(folder_path)
    except OSError as exc:
        if exc.errno == EEXIST and os.path.isdir(folder_path):
            pass
        else:
            raise


# Evaluate the estimated poses against the ground truth poses and save/plot the results.
# Returns the RMSE ATE and the EVO stats
# Inputs: poses_est: List of estimated poses, each on a [4x4] transformation matrix
#         poses_gt: List of ground truth poses, each on a [4x4] transformation matrix
#         is_monocular: True if the camera is monocular
def evaluate_evo(
    poses_est, poses_gt, is_monocular, plot_dir, label, save_metrics=True, save_plot=True
):

    if len(poses_est) == 0 or len(poses_gt) == 0:
        Printer.red("No poses to evaluate!")
        return None, None

    try:
        traj_est = PosePath3D(poses_se3=poses_est)
        traj_ref = PosePath3D(poses_se3=poses_gt)
        traj_est_aligned = traj_est  # PosePath3D(poses_se3=poses_est)
        R_a, t_a, s_a = traj_est_aligned.align(traj_ref=traj_ref, correct_scale=is_monocular)

        # poses_est_aligned = traj_est_aligned.poses_se3

        # Compute metrics
        pose_relation = metrics.PoseRelation.translation_part
        data = (traj_ref, traj_est_aligned)
        ape_metric = metrics.APE(pose_relation)
        ape_metric.process_data(data)
        ape_stat = ape_metric.get_statistic(metrics.StatisticsType.rmse)
        ape_stats = ape_metric.get_all_statistics()
        # Printer.green(f"RMSE ATE {ape_stat} [m]")
        # Printer.green(f"EVO stats: {json.dumps(ape_stats, indent=4)}")

        if save_metrics and plot_dir is not None:
            if label is None:
                label = ""
            target_metrics_filename = os.path.join(plot_dir, f"stats_{label}.json")
            with open(target_metrics_filename, "w", encoding="utf-8") as f:
                json.dump(ape_stats, f, indent=4)

            Printer.green(f"Saved metrics to {target_metrics_filename}")

        if save_plot:
            # Use the Agg backend for non-interactive matplotlib
            plt.switch_backend(
                "Agg"
            )  # This backend does not require a display and is suitable for saving figures to files without displaying them.

            plot_modes = [PlotMode.xy, PlotMode.yz, PlotMode.xyz]
            for plot_mode in plot_modes:
                fig = plt.figure()
                ax = evo.tools.plot.prepare_axis(fig, plot_mode)
                ax.set_title(f"ATE RMSE: {ape_stat}")
                evo.tools.plot.traj(ax, plot_mode, traj_ref, "--", "gray", "gt")
                evo.tools.plot.traj_colormap(
                    ax,
                    traj_est_aligned,
                    ape_metric.error,
                    plot_mode,
                    min_map=ape_stats["min"],
                    max_map=ape_stats["max"],
                )
                ax.legend()

                target_plot_filename = os.path.join(
                    plot_dir, f"evo_2dplot_{label}_{plot_mode.name}.png"
                )
                plt.savefig(target_plot_filename, dpi=90)
                plt.close(fig)  # Close the figure to free up memory

            Printer.green(f"Saved EVO plot to {target_plot_filename}")

        T_gt_est = poseRt(s_a * R_a, t_a)
        return ape_stats, T_gt_est
    except Exception as e:
        Printer.red(f"ERROR: [evaluate_evo] evaluating poses: {e}")
        traceback.print_exc()
        return None, None


# Evaluate the estimated poses against the ground truth poses and save/plot the results.
# Returns the RMSE ATE and the EVO stats
# Inputs: poses_est: List of estimated poses, each on a [4x4] transformation matrix
#         poses_gt: List of ground truth poses, each on a [4x4] transformation matrix
#         frame_ids: List of frame ids
#         is_monocular: True if the camera is monocular
def eval_ate(
    poses_est,
    poses_gt,
    frame_ids,
    curr_frame_id,
    is_final=False,
    is_monocular=False,
    save_dir=None,
    save_metrics=True,
    save_plot=True,
):
    if save_dir is None:
        save_metrics = False
        save_plot = False

    trj_data = dict()
    trj_id, trj_est, trj_gt = [], [], []

    for id, pose_est, pose_gt in zip(frame_ids, poses_est, poses_gt):
        trj_id.append(id)
        trj_est.append(pose_est.tolist())
        trj_gt.append(pose_gt.tolist())

    trj_data["trajectory_id"] = trj_id
    trj_data["trajectory_est"] = trj_est
    trj_data["trajectory_gt"] = trj_gt

    if save_dir is not None:
        plot_dir = os.path.join(save_dir, "plot")
        mkdir_p(plot_dir)
    else:
        plot_dir = None

    label_evo = "final" if is_final else "{:04}".format(curr_frame_id)

    ape_stats, T_gt_est = evaluate_evo(
        poses_est=poses_est,
        poses_gt=poses_gt,
        is_monocular=is_monocular,
        plot_dir=plot_dir,
        label=label_evo,
        save_metrics=save_metrics,
        save_plot=save_plot,
    )
    if ape_stats is not None:
        trj_data["ate"] = ape_stats["rmse"]

    if save_dir is not None:
        target_data_file = os.path.join(plot_dir, f"trajectory_{label_evo}.json")
        with open(target_data_file, "w", encoding="utf-8") as f:
            json.dump(trj_data, f, indent=4)

    return ape_stats, T_gt_est


def relative_pose_errors(poses_est, poses_gt, ambiguity=True):
    """
    Rotation and translation-direction errors, in degrees, of the relative pose of every pair of
    views (i < j).

    poses_est, poses_gt: (N, 4, 4) camera-to-world poses of the same N views. Each list can be in
    its own frame and scale: the relative rotations and the directions of the relative
    translations do not depend on either.
    ambiguity: fold the translation-direction error into [0, 90] degrees, as the VGGT and
    DUSt3R evaluations do, so that a baseline estimated with the opposite sign is not counted
    as a 180-degree error.

    Returns (rotation_errors, translation_direction_errors), each of shape (N * (N - 1) / 2,).
    A pair whose ground-truth or estimated baseline is zero gets a NaN translation error.
    """
    poses_est = np.asarray(poses_est, dtype=np.float64)
    poses_gt = np.asarray(poses_gt, dtype=np.float64)
    assert poses_est.shape == poses_gt.shape, "poses_est and poses_gt must have the same shape"
    i, j = np.triu_indices(len(poses_est), k=1)
    # pose of view j in the frame of view i
    rel_est = np.linalg.inv(poses_est[i]) @ poses_est[j]
    rel_gt = np.linalg.inv(poses_gt[i]) @ poses_gt[j]

    R_err = np.transpose(rel_gt[:, :3, :3], (0, 2, 1)) @ rel_est[:, :3, :3]
    cos_angle = np.clip((np.trace(R_err, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    rotation_errors = np.degrees(np.arccos(cos_angle))

    t_est = rel_est[:, :3, 3]
    t_gt = rel_gt[:, :3, 3]
    norms = np.linalg.norm(t_est, axis=1) * np.linalg.norm(t_gt, axis=1)
    cross = np.linalg.norm(np.cross(t_est, t_gt), axis=1)
    dot = np.sum(t_est * t_gt, axis=1)
    translation_errors = np.degrees(np.arctan2(cross, dot))  # in [0, 180], stable near 0 and 180
    translation_errors[norms < 1e-12] = np.nan
    if ambiguity:
        translation_errors = np.minimum(translation_errors, 180.0 - translation_errors)
    return rotation_errors, translation_errors


def pose_auc(rotation_errors, translation_errors, max_threshold=30):
    """
    Area under the accuracy curve of max(rotation error, translation-direction error), for
    thresholds from 1 to max_threshold degrees, in [0, 1]. This is the AUC@30 of the VGGT
    evaluation (the mAA@30 of DUSt3R). A NaN error counts as a failure.
    """
    errors = np.maximum(np.asarray(rotation_errors), np.asarray(translation_errors))
    if len(errors) == 0:
        return float("nan")
    errors = np.nan_to_num(errors, nan=np.inf)
    histogram, _ = np.histogram(errors, bins=np.arange(max_threshold + 1))
    return float(np.mean(np.cumsum(histogram) / len(errors)))


def evaluate_relative_poses(
    poses_est, poses_gt, accuracy_thresholds=(5, 15, 30), auc_thresholds=(5, 15, 30), ambiguity=True
):
    """
    Pairwise relative-pose metrics of camera-to-world poses (see relative_pose_errors()).

    Returns a dict with the number of pairs, the mean and median errors in degrees, the relative
    rotation and translation accuracies at each threshold (RRA@k, RTA@k: fraction of pairs with an
    error below k degrees) and the pose AUC at each threshold (AUC@k).
    """
    rotation_errors, translation_errors = relative_pose_errors(poses_est, poses_gt, ambiguity)
    stats = {"num_pairs": int(len(rotation_errors))}
    if len(rotation_errors) == 0:
        return stats
    t_err = np.nan_to_num(translation_errors, nan=np.inf)  # an undefined direction fails
    stats["rot_err_mean"] = float(np.mean(rotation_errors))
    stats["rot_err_median"] = float(np.median(rotation_errors))
    stats["tdir_err_mean"] = float(np.nanmean(translation_errors))
    stats["tdir_err_median"] = float(np.nanmedian(translation_errors))
    for k in accuracy_thresholds:
        stats[f"RRA@{k}"] = float(np.mean(rotation_errors < k))
        stats[f"RTA@{k}"] = float(np.mean(t_err < k))
    for k in auc_thresholds:
        stats[f"AUC@{k}"] = pose_auc(rotation_errors, translation_errors, max_threshold=k)
    return stats

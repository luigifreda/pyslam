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

Sessions: scene reconstruction from views that are added over time.

A session is created by SceneFromViewsBase.create_session(mode) and keeps the state of one
reconstruction, while the reconstructor keeps the model weights (several sessions can share it).

Modes:
- "incremental": every view is kept and every estimate can change when views are added.
- "streaming": bounded window. The first `anchors` views fix the solve and are then held; the
  latest views are refined; views that leave the window keep their last estimate.

All estimates of a session are in one gauge: the frame (and scale) of its first estimate. Each
view has a stable id; result() reports the current estimate of every view, the views changed by
the last update, and the pose of each view when it was first estimated.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SESSION_MODES = ("incremental", "streaming")


@dataclass(frozen=True)
class SessionCapabilities:
    native: bool  # extends the solve itself (False: re-runs reconstruct() on buffered views)
    bounded_memory: bool  # memory and time per update stay bounded as views are added
    refinable: bool  # refine() runs extra solver iterations


@dataclass
class ViewEstimate:
    """Current estimate of one view, in the session gauge."""

    pose: np.ndarray  # (4, 4) camera-to-world
    pose_at_arrival: np.ndarray  # (4, 4) camera-to-world when the view was first estimated
    intrinsics: Optional[np.ndarray] = None  # (3, 3) at the model resolution
    depth: Optional[np.ndarray] = None  # (H, W) camera-frame depth
    confidence: Optional[np.ndarray] = None  # (H, W)
    image: Optional[np.ndarray] = None  # (H, W, 3) uint8 BGR, as processed by the model
    point_cloud: object = None  # trimesh.PointCloud in world frame (None: built from depth)


# ---------------------------------------------------------------------------
# Similarity alignment between two estimates of the same views
# ---------------------------------------------------------------------------


def fit_sim3_from_poses(
    src_c2w: Sequence[np.ndarray],
    dst_c2w: Sequence[np.ndarray],
    src_depths: Optional[Sequence[Optional[np.ndarray]]] = None,
    dst_depths: Optional[Sequence[Optional[np.ndarray]]] = None,
    with_scale: bool = True,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Similarity (s, R, t) with dst ~= s * R * src + t, from two estimates of the same cameras.

    Rotation: chordal L2 mean of R_dst R_src^T (defined from a single view, unlike a fit on camera
    centres, which needs three non-collinear ones). Scale: median ratio of the depth maps of the
    same views when available (pixelwise, since a view keeps its resolution), otherwise the
    least-squares ratio of the spread of the camera centres; 1 when neither is observable.
    Translation: the one that maps the mean src centre to the mean dst centre.
    """
    src_c2w = np.asarray(src_c2w, dtype=np.float64)
    dst_c2w = np.asarray(dst_c2w, dtype=np.float64)
    assert src_c2w.shape == dst_c2w.shape and src_c2w.ndim == 3 and len(src_c2w) > 0

    M = np.einsum("nij,nkj->ik", dst_c2w[:, :3, :3], src_c2w[:, :3, :3])
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt

    cs, cd = src_c2w[:, :3, 3], dst_c2w[:, :3, 3]
    ms, md = cs.mean(axis=0), cd.mean(axis=0)

    s = 1.0
    if with_scale:
        s_depth = _depth_ratio(src_depths, dst_depths)
        if s_depth is not None:
            s = s_depth
        elif len(cs) >= 2:
            qs = (cs - ms) @ R.T
            den = float((qs * qs).sum())
            if den > 1e-12:
                s_centres = float(((cd - md) * qs).sum()) / den
                if s_centres > 0:
                    s = s_centres
    t = md - s * R @ ms
    return s, R, t


def _depth_ratio(src_depths, dst_depths, min_pixels=64) -> Optional[float]:
    if src_depths is None or dst_depths is None:
        return None
    ratios = []
    for ds, dd in zip(src_depths, dst_depths):
        if ds is None or dd is None or np.shape(ds) != np.shape(dd):
            continue
        ds, dd = np.asarray(ds, dtype=np.float64), np.asarray(dd, dtype=np.float64)
        valid = np.isfinite(ds) & np.isfinite(dd) & (ds > 1e-6) & (dd > 1e-6)
        if valid.sum() >= min_pixels:
            ratios.append(np.median(dd[valid] / ds[valid]))
    return float(np.median(ratios)) if ratios else None


def sim3_matrix(s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = t
    return T


def transform_pose(c2w: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Camera-to-world pose moved by the similarity (rotation stays orthonormal)."""
    out = np.eye(4)
    out[:3, :3] = R @ np.asarray(c2w)[:3, :3]
    out[:3, 3] = s * R @ np.asarray(c2w)[:3, 3] + t
    return out


def transform_point_cloud(pc, s: float, R: np.ndarray, t: np.ndarray):
    if pc is None:
        return None
    import trimesh

    vertices = s * np.asarray(pc.vertices) @ R.T + t
    colors = pc.colors if len(pc.colors) == len(vertices) else None
    return trimesh.PointCloud(vertices=vertices, colors=colors)


def point_cloud_from_depth(depth, K, c2w, image=None, mask=None):
    """World-frame trimesh.PointCloud from a camera-frame depth map (pinhole K, camera-to-world)."""
    import trimesh

    h, w = depth.shape
    if mask is None:
        mask = np.isfinite(depth) & (depth > 0)
    yy, xx = np.mgrid[0:h, 0:w]
    z = depth[mask]
    x = (xx[mask] - K[0, 2]) * z / K[0, 0]
    y = (yy[mask] - K[1, 2]) * z / K[1, 1]
    pts = np.stack([x, y, z], axis=-1) @ np.asarray(c2w)[:3, :3].T + np.asarray(c2w)[:3, 3]
    colors = image[mask] if image is not None else None
    return trimesh.PointCloud(vertices=pts, colors=colors)


# ---------------------------------------------------------------------------
# Session interface
# ---------------------------------------------------------------------------


class SceneFromViewsSession(ABC):
    """Reconstruction state for views added over time (see the module docstring)."""

    capabilities = SessionCapabilities(native=False, bounded_memory=False, refinable=False)

    def __init__(self, reconstructor, mode: str = "incremental", conf_percentile: float = 0.0):
        """
        Args:
            reconstructor: the SceneFromViewsBase that owns the model
            mode: "incremental" or "streaming"
            conf_percentile: points below this confidence percentile of their view are left out
                of the point clouds that result() builds from depth maps
        """
        if mode not in SESSION_MODES:
            raise ValueError(f"Invalid session mode {mode!r}: expected one of {SESSION_MODES}")
        self.reconstructor = reconstructor
        self.mode = mode
        self.conf_percentile = conf_percentile
        self._views: "OrderedDict[int, ViewEstimate]" = OrderedDict()
        self._updated: List[int] = []
        self._next_id = 0
        self._global_mesh = None

    # -- to implement -------------------------------------------------------

    @abstractmethod
    def add_views(self, images: List[np.ndarray], view_ids: Optional[List[int]] = None) -> List[int]:
        """
        Add views (BGR numpy images, as reconstruct() takes) and update the solve.

        Args:
            images: new views, in arrival order
            view_ids: stable ids for the new views (default: consecutive integers)

        Returns:
            Ids of the views estimated for the first time by this call (a session may buffer views
            until it can answer them, e.g. until the streaming anchors are complete).
        """

    def refine(self, iterations: Optional[int] = None) -> List[int]:
        """Run extra solver iterations on the current views. Returns the ids updated (none here)."""
        self._updated = []
        return []

    def reset(self) -> None:
        self._views.clear()
        self._updated = []
        self._next_id = 0
        self._global_mesh = None

    # -- shared -------------------------------------------------------------

    @property
    def view_ids(self) -> List[int]:
        """Ids of the views estimated so far, in arrival order."""
        return list(self._views)

    @property
    def num_views(self) -> int:
        return len(self._views)

    def _assign_ids(
        self, n: int, view_ids: Optional[List[int]], pending: Sequence[int] = ()
    ) -> List[int]:
        """Ids for n new views (default: consecutive), checked against the views already known
        (estimated, or `pending`: buffered but not estimated yet)."""
        if view_ids is None:
            view_ids = list(range(self._next_id, self._next_id + n))
        view_ids = [int(v) for v in view_ids]
        if len(view_ids) != n:
            raise ValueError(f"got {n} images and {len(view_ids)} view ids")
        if len(set(view_ids)) != n:
            raise ValueError(f"duplicate view ids: {view_ids}")
        taken = (set(self._views) | set(pending)) & set(view_ids)
        if taken:
            raise ValueError(f"view ids already in the session: {sorted(taken)}")
        self._next_id = max([self._next_id - 1] + view_ids) + 1
        return view_ids

    def _set_view(self, view_id: int, estimate: ViewEstimate) -> None:
        previous = self._views.get(view_id)
        if previous is not None:
            estimate.pose_at_arrival = previous.pose_at_arrival
        self._views[view_id] = estimate

    def result(self, view_ids: Optional[List[int]] = None, as_pointcloud: bool = True):
        """
        Current estimate as a SceneFromViewsResult (session gauge), with view_ids,
        updated_view_ids and poses_at_arrival set. Per-view lists follow `view_ids`
        (default: every view, in arrival order).
        """
        import trimesh

        from .scene_from_views_base import SceneFromViewsResult

        ids = self.view_ids if view_ids is None else [int(v) for v in view_ids]
        missing = [v for v in ids if v not in self._views]
        if missing:
            raise KeyError(f"unknown view ids: {missing}")
        views = [self._views[v] for v in ids]

        point_clouds = []
        for v in views:
            pc = v.point_cloud
            if pc is None and v.depth is not None and v.intrinsics is not None:
                mask = np.isfinite(v.depth) & (v.depth > 0)
                if v.confidence is not None and self.conf_percentile > 0:
                    mask &= v.confidence >= np.percentile(v.confidence, self.conf_percentile)
                pc = point_cloud_from_depth(v.depth, v.intrinsics, v.pose, v.image, mask)
            point_clouds.append(pc)

        valid_pcs = [pc for pc in point_clouds if pc is not None and len(pc.vertices) > 0]
        global_pc = None
        if as_pointcloud and valid_pcs:
            vertices = np.concatenate([np.asarray(pc.vertices) for pc in valid_pcs])
            has_colors = all(len(pc.colors) == len(pc.vertices) for pc in valid_pcs)
            colors = np.concatenate([np.asarray(pc.colors) for pc in valid_pcs]) if has_colors else None
            global_pc = trimesh.PointCloud(vertices=vertices, colors=colors)

        def _list(attr):
            values = [getattr(v, attr) for v in views]
            return values if all(x is not None for x in values) else None

        return SceneFromViewsResult(
            global_point_cloud=global_pc,
            global_mesh=None if as_pointcloud else self._global_mesh,
            camera_poses=[v.pose for v in views],
            processed_images=_list("image") or [],  # aligned with camera_poses, or empty
            depth_predictions=_list("depth"),
            point_clouds=point_clouds,
            intrinsics=_list("intrinsics"),
            confidences=_list("confidence"),
            view_ids=ids,
            updated_view_ids=[v for v in self._updated if v in set(ids)],
            poses_at_arrival=[v.pose_at_arrival for v in views],
        )


# ---------------------------------------------------------------------------
# Generic session: buffered re-runs of reconstruct() (works with every backend)
# ---------------------------------------------------------------------------


class BufferedSession(SceneFromViewsSession):
    """
    Session for any backend: each update re-runs reconstruct() on the buffered views and aligns
    the run to the session gauge with a similarity fitted on the views already estimated.

    incremental: the run covers every view; all estimates are updated (cost grows with the views).
    streaming: the run covers the `anchors` first views plus the `window` latest ones. Anchors are
    held once all of them are estimated, views that leave the window keep their last estimate,
    and their images are dropped (bounded memory and time per update).
    """

    capabilities = SessionCapabilities(native=False, bounded_memory=False, refinable=False)

    def __init__(
        self,
        reconstructor,
        mode: str = "incremental",
        anchors: int = 1,
        window: int = 11,
        min_views: int = 1,
        align: bool = True,
        keep_dense: bool = True,
        as_pointcloud: bool = True,
        conf_percentile: float = 0.0,
        **reconstruct_kwargs,
    ):
        """
        Args:
            reconstructor: SceneFromViewsBase whose reconstruct() runs each update
            mode: "incremental" or "streaming"
            anchors: streaming: first views kept in every run (they fix the solve). Keep it small:
                once the camera has moved away, anchors that no longer overlap the window can
                make the run fail (TUM fr1_desk: 4 anchors broke the trajectory at 5 and 15 Hz,
                1 only at 15 Hz, where the window spans 0.7 s)
            window: streaming: latest non-anchor views in every run
            min_views: views buffered before the first run (e.g. 2 for pairwise models)
            align: align each run to the previous estimates (False: keep the gauge of each run)
            keep_dense: streaming: keep depth, images and point clouds of views that left the
                window (False: keep their pose and intrinsics only)
            as_pointcloud: passed to reconstruct()
            **reconstruct_kwargs: passed to reconstruct() (e.g. optimizer, target_size)
        """
        super().__init__(reconstructor, mode=mode, conf_percentile=conf_percentile)
        if mode == "streaming":
            if anchors < 1 or window < 1:
                raise ValueError("streaming needs anchors >= 1 and window >= 1")
            self.capabilities = SessionCapabilities(native=False, bounded_memory=True, refinable=False)
        self.anchors = anchors
        self.window = window
        self.min_views = max(1, min_views)
        self.align = align
        self.keep_dense = keep_dense
        self.as_pointcloud = as_pointcloud
        self.reconstruct_kwargs = reconstruct_kwargs
        self._images: "OrderedDict[int, np.ndarray]" = OrderedDict()  # views that can enter a run
        self._order: List[int] = []  # every view id, in arrival order
        self._held: set = set()

    def reset(self) -> None:
        super().reset()
        self._images.clear()
        self._order = []
        self._held = set()

    def _run_ids(self) -> List[int]:
        if self.mode == "incremental":
            return list(self._order)
        anchor_ids = self._order[: self.anchors]
        others = [v for v in self._order[self.anchors :]][-self.window :]
        return anchor_ids + others

    def add_views(self, images, view_ids=None):
        if len(images) == 0:
            self._updated = []
            return []
        next_id = self._next_id
        view_ids = self._assign_ids(len(images), view_ids, pending=self._order)
        for v, img in zip(view_ids, images):
            self._images[v] = img
            self._order.append(v)
        if len(self._order) < self.min_views:
            self._updated = []
            return []

        run_ids = self._run_ids()
        try:
            result = self.reconstructor.reconstruct(
                [self._images[v] for v in run_ids],
                as_pointcloud=self.as_pointcloud,
                **self.reconstruct_kwargs,
            )
            # Some backends reject views and say which ones they kept (VGGT_ROBUST). The rejected
            # views keep their previous estimate, if any, and stay in the next runs.
            kept = getattr(result, "survivor_indices", None)
            if kept is not None:
                run_ids = [run_ids[i] for i in kept]
            if len(result.camera_poses) != len(run_ids):
                raise RuntimeError(
                    f"{type(self.reconstructor).__name__}.reconstruct() returned "
                    f"{len(result.camera_poses)} poses for {len(run_ids)} views: a session needs "
                    "one estimate per input view"
                )
        except Exception:
            # forget the new views, so that the caller can add them again
            for v in view_ids:
                del self._images[v]
                self._order.remove(v)
            self._next_id = next_id
            self._updated = []
            raise

        def _item(values, i):
            return values[i] if values is not None and i < len(values) else None

        # Similarity from the run gauge to the session gauge, fitted on the views estimated before.
        known = [i for i, v in enumerate(run_ids) if v in self._views]
        s, R, t = 1.0, np.eye(3), np.zeros(3)
        if self.align and known:
            s, R, t = fit_sim3_from_poses(
                [result.camera_poses[i] for i in known],
                [self._views[run_ids[i]].pose for i in known],
                [_item(result.depth_predictions, i) for i in known],
                [self._views[run_ids[i]].depth for i in known],
            )

        answered, updated = [], []
        for i, v in enumerate(run_ids):
            if v in self._held:
                continue
            depth = _item(result.depth_predictions, i)
            pose = transform_pose(result.camera_poses[i], s, R, t)
            estimate = ViewEstimate(
                pose=pose,
                pose_at_arrival=pose,
                intrinsics=_item(result.intrinsics, i),
                depth=None if depth is None else depth * s,
                confidence=_item(result.confidences, i),
                image=_item(result.processed_images, i),
                point_cloud=transform_point_cloud(_item(result.point_clouds, i), s, R, t),
            )
            if v not in self._views:
                answered.append(v)
            self._set_view(v, estimate)
            updated.append(v)

        if self.mode == "streaming":
            anchor_ids = self._order[: self.anchors]
            if len(anchor_ids) == self.anchors and all(v in self._views for v in anchor_ids):
                self._held.update(anchor_ids)
            in_window = set(self._run_ids())
            for v in list(self._images):
                if v not in in_window and v not in anchor_ids:
                    del self._images[v]  # left the window: it will not enter a run again
                    if not self.keep_dense and v in self._views:
                        est = self._views[v]
                        est.depth = est.confidence = est.image = est.point_cloud = None

        if result.global_mesh is not None and self.mode == "incremental":
            self._global_mesh = result.global_mesh.copy().apply_transform(sim3_matrix(s, R, t))
        self._updated = updated
        return answered

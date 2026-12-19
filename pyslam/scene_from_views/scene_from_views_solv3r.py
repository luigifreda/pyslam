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

SOLV3R: "Solv3R: 3D Looped Transformer as a Multi-view Solver", Kwak et al., 2026.
https://github.com/ubc-vision/solv3r

One state per view, updated by the same looped Transformer block at every call: a solve can be
continued, extended with new views, or partly held fixed. This wrapper exposes the one-shot solve
(reconstruct()) and native sessions (create_session()): "incremental" (views appended to the
solve, every view refined) and "streaming" (SOLV3R's StreamingSolver: bounded window).

The solv3r package is imported lazily, when a reconstructor is created.
NOTE: the code is Apache-2.0, the released weights are under the NVIDIA License (non-commercial
research and evaluation use only), see thirdparty/solv3r/LICENSES.
"""

from functools import lru_cache
from types import SimpleNamespace
from typing import List, Optional

import numpy as np

from .scene_from_views_base import SceneFromViewsBase, SceneFromViewsResult
from .scene_from_views_session import (
    SceneFromViewsSession,
    SessionCapabilities,
    ViewEstimate,
    fit_sim3_from_poses,
    transform_point_cloud,
    transform_pose,
)

SOLV3R_HF_REPO = "jgkwak/solv3r"  # Hugging Face repo of the released weights (downloaded on first use)


@lru_cache(maxsize=1)
def _solv3r():
    """The solv3r API, imported on first use (thirdparty/solv3r, see config_libs.yaml)."""
    import pyslam.config as config

    config.cfg.set_lib("solv3r")
    import solv3r
    import solv3r.images
    import solv3r.model

    return SimpleNamespace(
        Solv3R=solv3r.Solv3R,
        cameras_from_pose_enc=solv3r.cameras_from_pose_enc,
        autocast=solv3r.model.autocast,
        model_size=solv3r.images.model_size,
        resize=solv3r.images.resize,
        StreamingSolver=solv3r.StreamingSolver,
        StreamConfig=solv3r.StreamConfig,
        PRESETS=solv3r.PRESETS,
    )


def _to_numpy(x):
    import torch

    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x)


def _confidence_mask(conf: np.ndarray, percentile: float) -> np.ndarray:
    if percentile <= 0:
        return np.isfinite(conf)
    return conf >= np.percentile(conf, percentile)


class SceneFromViewsSolv3r(SceneFromViewsBase):
    """
    Scene reconstruction with SOLV3R (no intrinsics needed, no global alignment).

    Poses are camera-to-world in the frame of the first view; intrinsics are in pixels at the
    model resolution (long side 504, sides multiple of 14, no crop).
    """

    def __init__(
        self,
        device=None,
        model_path: Optional[str] = None,
        calls: int = 16,
        adaptive_tol: Optional[float] = None,
        min_calls: int = 4,
        max_calls: int = 64,
        conf_thres: float = 3.0,
        long_side: int = 504,
        **kwargs,
    ):
        """
        Args:
            device: 'cuda' or 'cpu' (default: cuda if available)
            model_path: local .safetensors file or Hugging Face repo id (default: the released
                weights, downloaded once into the Hugging Face cache)
            calls: solver calls of a one-shot solve (without adaptive_tol)
            adaptive_tol: stop when the relative state change of a call is below this value
                (SOLV3R's --adaptive, e.g. 0.02); None for a fixed number of calls
            min_calls, max_calls: bounds of the adaptive solve
            conf_thres: points below this confidence percentile of their view are filtered out
            long_side: model resolution (504 in training)
        """
        super().__init__(device=device, **kwargs)
        import torch

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        api = _solv3r()
        self.model = api.Solv3R.from_pretrained(
            checkpoint=model_path or SOLV3R_HF_REPO, device=self.device
        )
        self.calls = calls
        self.adaptive_tol = adaptive_tol
        self.min_calls = min_calls
        self.max_calls = max_calls
        self.conf_thres = conf_thres
        self.long_side = long_side

    # ------------------------------------------------------------------ images

    def model_size(self, image: np.ndarray):
        """(h, w) of the model input for an image of this size."""
        return tuple(_solv3r().model_size(*image.shape[:2], long_side=self.long_side))

    def preprocess_images(self, images: List[np.ndarray], size=None, **kwargs):
        """
        BGR (or gray / BGRA) uint8 images -> (S, 3, h, w) float tensor, RGB in [0, 1].
        Every image takes `size` (default: the model size of the first image), as in
        solv3r.load_images.
        """
        import cv2
        import torch

        api = _solv3r()
        if len(images) == 0:
            raise ValueError("no images")
        size = tuple(size) if size is not None else self.model_size(images[0])
        out = []
        for img in images:
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            elif img.shape[-1] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if img.dtype != np.uint8:
                img = np.clip(img, 0, 255).astype(np.uint8)
            x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float()[None] / 255.0
            out.append(api.resize(x, size))
        return torch.cat(out)

    @staticmethod
    def _images_bgr_float(processed_images) -> np.ndarray:
        """(S, 3, h, w) RGB tensor -> (S, h, w, 3) BGR float in [0, 1] (pyslam's convention)."""
        return _to_numpy(processed_images).transpose(0, 2, 3, 1)[..., ::-1].copy()

    # ------------------------------------------------------------------ solve

    def _solve(self, ctx, z=None, calls=None, adaptive_tol=None):
        """Fixed or adaptive solve from z (default: start state). Returns (z, number of calls)."""
        api = _solv3r()
        z = self.model.start(ctx) if z is None else z
        if adaptive_tol is None:
            calls = self.calls if calls is None else calls
            return self.model.solve(ctx, calls, z), calls
        call = 0
        with api.autocast():
            for call in range(1, self.max_calls + 1):
                z_next = self.model.step(z, ctx)
                change = float((z_next.float() - z.float()).norm() / z.float().norm().clamp_min(1e-9))
                z = z_next
                if call >= self.min_calls and change < adaptive_tol:
                    break
        return z, call

    def _decode(self, z, ctx):
        """Decoded solve as numpy: c2w (S, 4, 4), K (S, 3, 3), depth (S, h, w), conf, world_points."""
        api = _solv3r()
        pred = self.model.decode(z, ctx)
        c2w, K = api.cameras_from_pose_enc(pred["pose_enc"], (ctx.H, ctx.W))
        depth = _to_numpy(pred["depth"])
        if depth.ndim == 4:
            depth = depth[..., 0]
        return {
            "c2w": _to_numpy(c2w).astype(np.float64),
            "K": _to_numpy(K).astype(np.float64),
            "depth": depth,
            "depth_conf": _to_numpy(pred["depth_conf"]),
            "world_points": _to_numpy(pred["world_points"]),
            "world_points_conf": _to_numpy(pred.get("world_points_conf", pred["depth_conf"])),
        }

    def infer(self, processed_images, **kwargs):
        """
        Encode the views and solve them. kwargs can override calls, adaptive_tol and conf_thres.
        Returns a dict of numpy arrays (see _decode) plus "calls" and "conf_thres".
        """
        ctx = self.model.encode(processed_images.to(self.device))
        z, calls = self._solve(
            ctx,
            calls=kwargs.get("calls", self.calls),
            adaptive_tol=kwargs.get("adaptive_tol", self.adaptive_tol),
        )
        out = self._decode(z, ctx)
        out["calls"] = calls
        out["conf_thres"] = kwargs.get("conf_thres", self.conf_thres)
        return out

    def postprocess_results(
        self,
        raw_output,
        images: List[np.ndarray],
        processed_images,
        as_pointcloud: bool = True,
        **kwargs,
    ) -> SceneFromViewsResult:
        import trimesh

        from pyslam.utilities.dust3r import convert_mv_output_to_geometry

        imgs = self._images_bgr_float(processed_images)  # (S, h, w, 3)
        pts = raw_output["world_points"]
        confs = [c for c in raw_output["world_points_conf"]]
        masks = [_confidence_mask(c, raw_output["conf_thres"]) for c in confs]
        S = len(confs)

        global_pc, global_mesh = convert_mv_output_to_geometry(
            imgs=imgs, pts3d=pts, mask=masks, as_pointcloud=as_pointcloud
        )
        point_clouds = []
        for i in range(S):
            p, m = pts[i][masks[i]], masks[i]
            point_clouds.append(
                trimesh.PointCloud(vertices=p.reshape(-1, 3), colors=imgs[i][m].reshape(-1, 3))
                if len(p) > 0
                else None
            )
        return SceneFromViewsResult(
            global_point_cloud=global_pc,
            global_mesh=global_mesh,
            camera_poses=[raw_output["c2w"][i] for i in range(S)],  # already camera-to-world
            processed_images=[(imgs[i] * 255).astype(np.uint8) for i in range(S)],
            depth_predictions=[raw_output["depth"][i] for i in range(S)],
            point_clouds=point_clouds,
            intrinsics=[raw_output["K"][i] for i in range(S)],
            confidences=[raw_output["depth_conf"][i] for i in range(S)],
        )

    # ------------------------------------------------------------------ sessions

    def create_session(self, mode: str = "incremental", native: bool = True, **kwargs):
        """
        Native SOLV3R sessions (native=False: the generic BufferedSession of the base class).

        incremental: Solv3rIncrementalSession(calls=8, align=True, conf_percentile=conf_thres)
        streaming: Solv3rStreamingSession(config="L8", keep_dense=True, conf_percentile=conf_thres)
        """
        if not native:
            return super().create_session(mode=mode, **kwargs)
        kwargs.setdefault("conf_percentile", self.conf_thres)
        if mode == "incremental":
            return Solv3rIncrementalSession(self, **kwargs)
        if mode == "streaming":
            return Solv3rStreamingSession(self, **kwargs)
        raise ValueError(f"Invalid session mode {mode!r}: expected 'incremental' or 'streaming'")


class Solv3rIncrementalSession(SceneFromViewsSession):
    """
    New views join the ongoing solve (Solv3R.add_views) and the solve continues for `calls`
    calls, which also refines the views solved before. Memory and time grow with the views.
    """

    capabilities = SessionCapabilities(native=True, bounded_memory=False, refinable=True)

    def __init__(self, reconstructor: SceneFromViewsSolv3r, calls: int = 8, align: bool = True,
                 conf_percentile: float = 3.0):
        """
        Args:
            calls: solver calls after each add_views() (SOLV3R's incremental example uses 8-12)
            align: keep the gauge of the first update (fit a similarity on the views solved
                before); SOLV3R already fixes the frame to view 0, so this mainly fixes the scale
            conf_percentile: confidence percentile below which points are left out
        """
        super().__init__(reconstructor, mode="incremental", conf_percentile=conf_percentile)
        self.calls = calls
        self.align = align
        self._z = self._ctx = self._size = None
        self._order: List[int] = []  # solve row -> view id
        self._images: List[np.ndarray] = []  # solve row -> (h, w, 3) BGR float in [0, 1]

    def reset(self) -> None:
        super().reset()
        self._z = self._ctx = self._size = None
        self._order, self._images = [], []

    def add_views(self, images, view_ids=None):
        if len(images) == 0:
            self._updated = []
            return []
        rec = self.reconstructor
        view_ids = self._assign_ids(len(images), view_ids)
        if self._size is None:
            self._size = rec.model_size(images[0])
        x = rec.preprocess_images(images, size=self._size).to(rec.device)
        if self._z is None:
            ctx = rec.model.encode(x)
            z = rec.model.start(ctx)
        else:
            z, ctx = rec.model.add_views(self._z, self._ctx, x)
        z, _ = rec._solve(ctx, z, calls=self.calls)
        # commit the new views only now: a failed solve leaves the session unchanged
        self._z, self._ctx = z, ctx
        self._order += view_ids
        self._images += list(rec._images_bgr_float(x))
        self._store()
        return view_ids

    def refine(self, iterations: Optional[int] = None):
        if self._z is None or iterations == 0:
            self._updated = []
            return []
        rec = self.reconstructor
        calls = self.calls if iterations is None else iterations
        self._z, _ = rec._solve(self._ctx, self._z, calls=calls)
        self._store()
        return list(self._updated)

    def _store(self):
        import trimesh

        out = self.reconstructor._decode(self._z, self._ctx)
        known = [i for i, v in enumerate(self._order) if v in self._views]
        s, R, t = 1.0, np.eye(3), np.zeros(3)
        if self.align and known:
            s, R, t = fit_sim3_from_poses(
                [out["c2w"][i] for i in known],
                [self._views[self._order[i]].pose for i in known],
                [out["depth"][i] for i in known],
                [self._views[self._order[i]].depth for i in known],
            )
        for i, v in enumerate(self._order):
            img = self._images[i]
            m = _confidence_mask(out["world_points_conf"][i], self.conf_percentile)
            pc = trimesh.PointCloud(
                vertices=out["world_points"][i][m].reshape(-1, 3), colors=img[m].reshape(-1, 3)
            )
            pose = transform_pose(out["c2w"][i], s, R, t)
            self._set_view(
                v,
                ViewEstimate(
                    pose=pose,
                    pose_at_arrival=pose,
                    intrinsics=out["K"][i],
                    depth=out["depth"][i] * s,
                    confidence=out["depth_conf"][i],
                    image=(img * 255).astype(np.uint8),
                    point_cloud=transform_point_cloud(pc, s, R, t),
                ),
            )
        self._updated = list(self._order)


class Solv3rStreamingSession(SceneFromViewsSession):
    """
    SOLV3R's StreamingSolver: every frame is answered when it arrives, in the frame of the first
    frame. The window holds the anchors (first frames, solved once then held), a strided memory of
    older frames (held), the recent frames (refined) and the new frame; memory and time per frame
    stay bounded. Nothing is answered before the anchors are complete.

    result(): camera_poses are the latest estimates (refined until the frame leaves the recent
    window), poses_at_arrival the online answers; depth maps are those decoded on arrival.
    """

    capabilities = SessionCapabilities(native=True, bounded_memory=True, refinable=False)

    def __init__(self, reconstructor: SceneFromViewsSolv3r, config="L8", keep_dense: bool = True,
                 conf_percentile: float = 3.0, **config_overrides):
        """
        Args:
            config: SOLV3R preset name ("L8", "L4", "S4") or a solv3r.StreamConfig
            keep_dense: keep depth, confidence and image of every frame (False: poses and
                intrinsics only, for long sequences)
            conf_percentile: confidence percentile below which points are left out
            **config_overrides: StreamConfig fields (anchors, recent, memory, memory_stride, calls,
                anchor_calls, refresh_tau, refresh_check)
        """
        super().__init__(reconstructor, mode="streaming", conf_percentile=conf_percentile)
        api = _solv3r()
        cfg = api.PRESETS[config] if isinstance(config, str) else config
        if config_overrides:
            from dataclasses import replace

            cfg = replace(cfg, **config_overrides)
        self.config = cfg
        self.keep_dense = keep_dense
        self._solver = api.StreamingSolver(reconstructor.model, cfg, depth=keep_dense)
        self._frame_ids: List[int] = []  # solver frame index -> view id
        self._pending_images = {}  # solver frame index -> BGR uint8, until answered
        self._size = None

    def reset(self) -> None:
        super().reset()
        api = _solv3r()
        self._solver = api.StreamingSolver(self.reconstructor.model, self.config, depth=self.keep_dense)
        self._frame_ids, self._pending_images, self._size = [], {}, None

    def _current_pose(self, f: int) -> np.ndarray:
        # Mirrors StreamingSolver.result() (c2w_exit) for one frame, without stacking every frame.
        # NOTE: reads StreamingSolver internals (R, C, R_last, C_last, R_exit, C_exit, recent) of
        # the pinned solv3r commit (scripts/install_thirdparty.sh).
        sv = self._solver
        if f < sv.cfg.anchors:
            R, C = sv.R[f], sv.C[f]
        elif f in sv.R_exit:
            R, C = sv.R_exit[f], sv.C_exit[f]
        else:
            R, C = sv.R_last[f], sv.C_last[f]
        return self._to_pose(R, C)

    @staticmethod
    def _to_pose(R, C) -> np.ndarray:
        def _f64(x):
            return x.detach().cpu().double().numpy() if hasattr(x, "detach") else np.asarray(x, np.float64)

        T = np.eye(4)
        T[:3, :3], T[:3, 3] = _f64(R), _f64(C)
        return T

    def add_views(self, images, view_ids=None):
        if len(images) == 0:
            self._updated = []
            return []
        rec = self.reconstructor
        view_ids = self._assign_ids(len(images), view_ids, pending=self._frame_ids)
        if self._size is None:
            self._size = rec.model_size(images[0])
        sv = self._solver
        answered_frames = []
        # A frame that leaves the recent window during a push gets its last update in that push.
        was_recent = set(sv.recent)
        for v, img in zip(view_ids, images):
            x = rec.preprocess_images([img], size=self._size)
            f = len(self._frame_ids)
            self._frame_ids.append(v)
            if self.keep_dense:
                self._pending_images[f] = (rec._images_bgr_float(x)[0] * 255).astype(np.uint8)
            was_recent |= set(sv.recent)
            answered_frames += sv.push(x[0].to(rec.device))

        for f in answered_frames:
            v = self._frame_ids[f]
            depth = conf = image = None
            if self.keep_dense:
                # Move the arrival decodings out of the solver (it would keep them for every frame).
                depth, conf = sv.depths.pop(f, None), sv.confs.pop(f, None)
                image = self._pending_images.pop(f, None)
            self._views[v] = ViewEstimate(
                pose=self._current_pose(f),
                pose_at_arrival=self._to_pose(sv.R[f], sv.C[f]),
                intrinsics=_to_numpy(sv.K[f]).astype(np.float64),
                depth=depth,
                confidence=conf,
                image=image,
            )
        # Frames refined by these pushes: the answered ones, the recent window, and the frames that
        # were in it before (those that left it now hold their exit pose).
        refined = sorted(set(answered_frames) | set(sv.recent) | was_recent)
        for f in refined:
            est = self._views.get(self._frame_ids[f])
            if est is not None:
                est.pose = self._current_pose(f)
        self._updated = [self._frame_ids[f] for f in refined if self._frame_ids[f] in self._views]
        return [self._frame_ids[f] for f in answered_frames]

    @property
    def ms_per_frame(self) -> float:
        ms = self._solver.ms
        return float(np.mean(ms[1:])) if len(ms) > 1 else 0.0

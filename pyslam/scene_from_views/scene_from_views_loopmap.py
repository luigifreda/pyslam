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

LOOPMAP: "Structure-from-Motion by Looping a Feedforward Transformer", Meta Reality Labs, 2026.
https://github.com/facebookresearch/loopmap

A pretrained feedforward model (VGGT-Omega) is looped at test time: the images are encoded once,
then the same weights refine a latent state pass after pass until an adaptive stopping rule
(latent-token RMSE) fires. One call reconstructs all views (camera-to-world poses, intrinsics,
z-depth and world points, in the frame of the first view, up to scale). There is no confidence
output: points are filtered with LoopMap's own edge mask (MapAnything's rule).

A loop can be resumed but not extended with new views, so views added over time use the generic
BufferedSession of the base class.

The loopmap package is imported lazily, when a reconstructor is created.
NOTE: code and weights are under the FAIR Noncommercial Research License. The weights (Hugging
Face facebook/loopmap, 4.6 GB) are gated: accept the license on the model page, then log in with
`hf auth login` before the first use.
"""

from functools import lru_cache
from types import SimpleNamespace
from typing import List, Optional

import numpy as np

from .scene_from_views_base import SceneFromViewsBase, SceneFromViewsResult

LOOPMAP_HF_REPO = "facebook/loopmap"  # Hugging Face repo of the released (gated) weights
LOOPMAP_PATCH_SIZE = 16  # sides of the inference grid are multiples of the patch size


@lru_cache(maxsize=1)
def _loopmap():
    """The loopmap API, imported on first use (thirdparty/loopmap, see config_libs.yaml)."""
    import pyslam.config as config

    config.cfg.set_lib("loopmap")
    import loopmap
    from loopmap.inference import inference_size_hw
    from loopmap.utils.edges import non_edge_masks

    return SimpleNamespace(
        LoopMapper=loopmap.LoopMapper,
        AdaptiveStoppingConfig=loopmap.AdaptiveStoppingConfig,
        MemoryEfficientInference=loopmap.MemoryEfficientInference,
        inference_size_hw=inference_size_hw,
        non_edge_masks=non_edge_masks,
    )


def _to_numpy(x):
    import torch

    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x)


class SceneFromViewsLoopMap(SceneFromViewsBase):
    """
    Scene reconstruction with LOOPMAP (no intrinsics needed, no global alignment).

    Poses are camera-to-world (OpenCV axes) in the frame of the first view, up to scale;
    intrinsics are in pixels at the model resolution (long side 512, sides multiple of 16).
    """

    def __init__(
        self,
        device=None,
        model_path: Optional[str] = None,
        max_steps: Optional[int] = None,
        adaptive_stopping: bool = True,
        adaptive_cutoff: Optional[float] = None,
        memory_efficient: bool = False,
        long_side: int = 512,
        resize_policy: str = "strict",
        filter_edges: bool = True,
        **kwargs,
    ):
        """
        Args:
            device: 'cuda' or 'cpu' (default: cuda if available)
            model_path: local .safetensors file, or Hugging Face repo id (default: the released
                weights, downloaded once into the Hugging Face cache; gated, see the module notes)
            max_steps: bound on the refinement passes (None: LoopMap's default, 32); with
                adaptive_stopping=False, exactly this many passes
            adaptive_stopping: stop when the latent-token RMSE between passes falls below the
                cutoff (LoopMap's default rule); False for a fixed number of passes
            adaptive_cutoff: cutoff of the stopping rule (None: LoopMap's default)
            memory_efficient: LoopMap's MemoryEfficientInference (lower peak VRAM, a bit slower)
            long_side: long side of the inference grid (512 as in LoopMap's loader)
            resize_policy: 'strict' rejects views whose aspect ratio differs by more than 1% from
                the first view; 'stretch' resizes every view to the first view's grid
            filter_edges: drop depth/normal edge points (flying pixels) from the point clouds
        """
        super().__init__(device=device, **kwargs)
        import torch

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        if resize_policy not in ("strict", "stretch"):
            raise ValueError("resize_policy must be 'strict' or 'stretch'")

        self.mapper = self._load_mapper(model_path)
        if memory_efficient:
            self.mapper.model.memory_efficient_inference = _loopmap().MemoryEfficientInference()
        self.max_steps = max_steps
        self.adaptive_stopping = adaptive_stopping
        self.adaptive_cutoff = adaptive_cutoff
        self.long_side = long_side
        self.resize_policy = resize_policy
        self.filter_edges = filter_edges

    def _load_mapper(self, model_path: Optional[str]):
        import os

        api = _loopmap()
        if model_path is not None and os.path.isfile(model_path):
            return api.LoopMapper.from_checkpoint(model_path, device=self.device)
        try:
            return api.LoopMapper.from_pretrained(model_path or LOOPMAP_HF_REPO, device=self.device)
        except Exception as e:
            if type(e).__name__ in ("GatedRepoError", "RepositoryNotFoundError"):
                raise RuntimeError(
                    f"cannot download the LoopMap weights ({model_path or LOOPMAP_HF_REPO}): the "
                    "repo is gated. Accept the license at https://huggingface.co/facebook/loopmap, "
                    "then run `hf auth login` (or pass model_path=<local .safetensors file>)."
                ) from e
            raise

    # ------------------------------------------------------------------ images

    def model_size(self, image: np.ndarray):
        """(h, w) of the model input for an image of this size."""
        return tuple(
            _loopmap().inference_size_hw(
                *image.shape[:2], long_side=self.long_side, patch_size=LOOPMAP_PATCH_SIZE
            )
        )

    def preprocess_images(self, images: List[np.ndarray], size=None, **kwargs):
        """
        BGR (or gray / BGRA) uint8 images -> (S, 3, h, w) float tensor, RGB in [0, 1].
        Every view takes `size` (default: the model size of the first view) with PIL bicubic
        resampling, as loopmap.load_images does.
        """
        import cv2
        import torch
        from PIL import Image

        if len(images) == 0:
            raise ValueError("no images")
        resize_policy = kwargs.get("resize_policy", self.resize_policy)
        size = tuple(size) if size is not None else self.model_size(images[0])
        ratio0 = images[0].shape[1] / images[0].shape[0]
        out = []
        for i, img in enumerate(images):
            if resize_policy == "strict" and not np.isclose(
                img.shape[1] / img.shape[0], ratio0, rtol=0.01
            ):
                raise ValueError(
                    f"view {i} differs in aspect ratio from the first view; crop the views to a "
                    "common ratio or set resize_policy='stretch'"
                )
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            elif img.shape[-1] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if img.dtype != np.uint8:
                img = np.clip(img, 0, 255).astype(np.uint8)
            img = Image.fromarray(np.ascontiguousarray(img)).resize(
                (size[1], size[0]), Image.Resampling.BICUBIC
            )
            out.append(np.asarray(img, dtype=np.float32) / 255.0)
        return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).contiguous()

    @staticmethod
    def _images_bgr_float(processed_images) -> np.ndarray:
        """(S, 3, h, w) RGB tensor -> (S, h, w, 3) BGR float in [0, 1] (pyslam's convention)."""
        return _to_numpy(processed_images).transpose(0, 2, 3, 1)[..., ::-1].copy()

    # ------------------------------------------------------------------ inference

    def _stopping(self, adaptive_stopping: bool, adaptive_cutoff: Optional[float]):
        """The adaptive_stopping argument of LoopMapper.loop()."""
        if not adaptive_stopping:
            return False
        if adaptive_cutoff is None:
            return None  # LoopMap's default rule
        return _loopmap().AdaptiveStoppingConfig(cutoff=adaptive_cutoff)

    def infer(self, processed_images, **kwargs):
        """
        Run the loop on all views. kwargs can override max_steps, adaptive_stopping and
        adaptive_cutoff. Returns the reconstruction of the stopping pass as numpy arrays
        (camera_to_world, intrinsics, depth, points) plus the loop statistics.
        """
        max_steps = kwargs.get("max_steps", self.max_steps)
        adaptive_stopping = kwargs.get("adaptive_stopping", self.adaptive_stopping)
        adaptive_cutoff = kwargs.get("adaptive_cutoff", self.adaptive_cutoff)
        if not adaptive_stopping and max_steps is None:
            raise ValueError("adaptive_stopping=False needs max_steps")
        result = self.mapper.loop(
            processed_images.to(self.device),
            max_steps=max_steps,
            adaptive_stopping=self._stopping(adaptive_stopping, adaptive_cutoff),
        )
        rec = result.stop_result
        return {
            "camera_to_world": _to_numpy(rec.camera_to_world).astype(np.float64),
            "intrinsics": _to_numpy(rec.intrinsics).astype(np.float64),
            "depth": _to_numpy(rec.depth),
            "points": _to_numpy(rec.points),
            "stop_step": int(result.stop_step),
            "executed_steps": int(result.executed_steps),
            "stopped": bool(result.stopped),
            "filter_edges": kwargs.get("filter_edges", self.filter_edges),
        }

    def _point_masks(self, raw_output) -> np.ndarray:
        """(S, h, w) bool: finite points with positive depth, minus edges if requested."""
        pts, depth = raw_output["points"], raw_output["depth"]
        mask = np.isfinite(pts).all(axis=-1) & np.isfinite(depth) & (depth > 0)
        if raw_output["filter_edges"]:
            mask &= _loopmap().non_edge_masks(pts, raw_output["camera_to_world"])
        return mask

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
        pts = raw_output["points"]
        masks = self._point_masks(raw_output)
        S = len(pts)

        global_pc, global_mesh = convert_mv_output_to_geometry(
            imgs=imgs, pts3d=pts, mask=list(masks), as_pointcloud=as_pointcloud
        )
        point_clouds = []
        for i in range(S):
            p = pts[i][masks[i]]
            point_clouds.append(
                trimesh.PointCloud(vertices=p.reshape(-1, 3), colors=imgs[i][masks[i]].reshape(-1, 3))
                if len(p) > 0
                else None
            )
        return SceneFromViewsResult(
            global_point_cloud=global_pc,
            global_mesh=global_mesh,
            camera_poses=[raw_output["camera_to_world"][i] for i in range(S)],  # already c2w
            processed_images=[(imgs[i] * 255).astype(np.uint8) for i in range(S)],
            depth_predictions=[raw_output["depth"][i] for i in range(S)],
            point_clouds=point_clouds,
            intrinsics=[raw_output["intrinsics"][i] for i in range(S)],
            confidences=None,  # LoopMap has no confidence output
        )

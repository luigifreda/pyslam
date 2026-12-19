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

import cv2
import numpy as np
from typing import List, Optional, Tuple
import trimesh


def image_to_rgb(image: np.ndarray) -> np.ndarray:
    """BGR (pySLAM's convention, OpenCV), BGRA or gray image -> 3-channel RGB. Alpha is dropped."""
    if image.ndim == 2 or image.shape[2] == 1:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def depth_from_world_points(
    pts3d_world: np.ndarray, cam2world: np.ndarray, mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Compute a camera-frame depth map from a world-frame pointmap.

    Args:
        pts3d_world: [H, W, 3] (or [H*W, 3]) points in world coordinates
        cam2world: [4, 4] camera-to-world pose of the view (rigid: its rotation must be
            orthonormal, so a Sim(3) matrix with a scale is not valid)
        mask: Optional [H, W] boolean mask; depth is 0 outside the mask

    Returns:
        [H, W] depth map (z-coordinate of the points in the camera frame)
    """
    pts3d_world = np.asarray(pts3d_world)
    cam2world = np.asarray(cam2world, dtype=np.float64)
    if mask is not None:
        h, w = np.asarray(mask).shape[:2]
    else:
        h, w = pts3d_world.shape[:2]
    pts = pts3d_world.reshape(-1, 3).astype(np.float64)
    R = cam2world[:3, :3]
    t = cam2world[:3, 3]
    # z_cam = (R^T (p - t))_z = R[:, 2] . (p - t)
    depth = ((pts - t) @ R[:, 2]).reshape(h, w).astype(pts3d_world.dtype)
    if mask is not None:
        depth = np.where(np.asarray(mask).reshape(h, w), depth, 0).astype(pts3d_world.dtype)
    return depth


class SceneFromViewsResult:
    """
    Result structure for scene reconstruction from multiple views.

    Attributes:
        global_point_cloud: trimesh.PointCloud or None - Merged point cloud in world coordinates
        global_mesh: trimesh.Trimesh or None - Merged mesh in world coordinates
        camera_poses: List[np.ndarray] - List of camera-to-world transformation matrices (4x4)
        processed_images: List[np.ndarray] - List of processed images (as used by the model)
        depth_predictions: List[np.ndarray] or None - List of depth maps (H, W) if available
        point_clouds: List[PointCloud] or None - List of per-view point clouds (camera or world frame)
        intrinsics: List[np.ndarray] or None - List of camera intrinsic matrices (3x3) if available
        confidences: List[np.ndarray] or None - List of confidence maps (H, W) if available

    Session attributes (set by SceneFromViewsSession.result(), None for a one-shot reconstruct()):
        view_ids: List[int] or None - Stable id of each view, aligned with the per-view lists above
        updated_view_ids: List[int] or None - Views whose estimate changed in the last session update
        poses_at_arrival: List[np.ndarray] or None - Camera-to-world pose of each view when it was
            first estimated (streaming: the online answer, which later refinements do not change)
    """

    def __init__(
        self,
        global_point_cloud: Optional[trimesh.PointCloud] = None,
        global_mesh: Optional[trimesh.Trimesh] = None,
        camera_poses: Optional[List[np.ndarray]] = None,
        processed_images: Optional[List[np.ndarray]] = None,
        depth_predictions: Optional[List[np.ndarray]] = None,
        point_clouds: Optional[List] = None,
        intrinsics: Optional[List[np.ndarray]] = None,
        confidences: Optional[List[np.ndarray]] = None,
        view_ids: Optional[List[int]] = None,
        updated_view_ids: Optional[List[int]] = None,
        poses_at_arrival: Optional[List[np.ndarray]] = None,
    ):
        self.global_point_cloud = global_point_cloud
        self.global_mesh = global_mesh
        self.camera_poses = camera_poses if camera_poses is not None else []
        self.processed_images = processed_images if processed_images is not None else []
        self.depth_predictions = depth_predictions
        self.point_clouds = point_clouds
        self.intrinsics = intrinsics
        self.confidences = confidences
        self.view_ids = view_ids
        self.updated_view_ids = updated_view_ids
        self.poses_at_arrival = poses_at_arrival


class SceneFromViewsBase:
    """
    Base class for scene reconstruction from multiple views.

    This class defines the interface for different 3D reconstruction models
    that can recover a 3D scene from a set of images.
    """

    def __init__(self, device=None, **kwargs):
        """
        Initialize the scene reconstruction model.

        Args:
            device: Device to run inference on (e.g., 'cuda', 'cpu')
            **kwargs: Additional model-specific parameters
        """
        self.device = device
        self.model = None
        self._temp_dirs = []  # temporary dirs created during a reconstruct() call

    def _make_temp_dir(self, suffix: str = "") -> str:
        """Create a temporary directory that is removed at the end of reconstruct()."""
        import tempfile

        if not hasattr(self, "_temp_dirs"):
            self._temp_dirs = []
        temp_dir = tempfile.mkdtemp(suffix=suffix)
        self._temp_dirs.append(temp_dir)
        return temp_dir

    def _cleanup_temp_dirs(self):
        """Remove temporary directories created with _make_temp_dir()."""
        import shutil

        for temp_dir in getattr(self, "_temp_dirs", []):
            shutil.rmtree(temp_dir, ignore_errors=True)
        self._temp_dirs = []

    def create_session(self, mode: str = "incremental", **kwargs):
        """
        Create a session that reconstructs a scene from views added over time.

        Args:
            mode: "incremental" (every view is kept and every estimate can be updated) or
                "streaming" (bounded window: the first views anchor the solve, older views leave it
                and keep their last estimate)
            **kwargs: Session parameters (see BufferedSession and the backend's own sessions)

        Returns:
            SceneFromViewsSession. This default is the generic BufferedSession, which re-runs
            reconstruct() on the buffered views and aligns each run to the previous estimates;
            backends that can extend a solve natively (e.g. SOLV3R) override this method.
        """
        from .scene_from_views_session import BufferedSession

        return BufferedSession(self, mode=mode, **kwargs)

    def reconstruct(
        self, images: List[np.ndarray], as_pointcloud: bool = True, **kwargs
    ) -> SceneFromViewsResult:
        """
        Reconstruct a 3D scene from multiple views.

        This method implements the shared reconstruction pipeline:
        1. Preprocess images
        2. Run inference
        3. Postprocess results
        4. Optionally apply scene optimizer as post-processing

        Args:
            images: List of input images (BGR, pySLAM's convention, numpy arrays)
            as_pointcloud: If True, return point cloud; if False, return mesh
            **kwargs: Additional reconstruction parameters (model-specific):
                - optimizer: Optional SceneOptimizerBase instance for post-processing
                - optimizer_kwargs: Optional kwargs to pass to optimizer

        Returns:
            SceneFromViewsResult: Result containing point cloud/mesh, poses, images, etc.
        """
        try:
            return self._reconstruct(images, as_pointcloud=as_pointcloud, **kwargs)
        finally:
            self._cleanup_temp_dirs()

    def _reconstruct(
        self, images: List[np.ndarray], as_pointcloud: bool = True, **kwargs
    ) -> SceneFromViewsResult:
        if len(images) == 0:
            raise ValueError("no images")

        # Step 1: Preprocess images
        processed_images = self.preprocess_images(images, **kwargs)

        # Step 2: Run inference
        raw_output = self.infer(processed_images, **kwargs)

        # Step 3: Postprocess results
        result = self.postprocess_results(
            raw_output=raw_output,
            images=images,
            processed_images=processed_images,
            as_pointcloud=as_pointcloud,
            **kwargs,
        )

        # Step 4: Optionally apply scene optimizer as post-processing
        optimizer = kwargs.get("optimizer", None)
        if optimizer is not None:
            from pyslam.scene_from_views.optimizers import SceneOptimizerBase

            if isinstance(optimizer, SceneOptimizerBase):
                if optimizer.can_optimize_from_result(result):
                    optimizer_kwargs = kwargs.get("optimizer_kwargs", {})
                    result = self.apply_optimizer_postprocessing(
                        result, optimizer, processed_images, **optimizer_kwargs
                    )
                else:
                    import warnings

                    warnings.warn(
                        f"Optimizer {optimizer.optimizer_type} cannot process this result. "
                        "Skipping optimizer post-processing."
                    )

        return result

    def apply_optimizer_postprocessing(
        self,
        result: SceneFromViewsResult,
        optimizer,
        processed_images: List = None,
        **optimizer_kwargs,
    ) -> SceneFromViewsResult:
        """
        Apply a scene optimizer as post-processing step on a SceneFromViewsResult.

        Args:
            result: SceneFromViewsResult from initial reconstruction
            optimizer: SceneOptimizerBase instance to apply
            processed_images: Preprocessed images used for initial reconstruction
            **optimizer_kwargs: Additional parameters for the optimizer

        Returns:
            SceneFromViewsResult: Updated result with optimized poses/depths/intrinsics
        """
        from pyslam.scene_from_views.optimizers import SceneOptimizerBase

        if not isinstance(optimizer, SceneOptimizerBase):
            raise TypeError(
                f"optimizer must be an instance of SceneOptimizerBase, got {type(optimizer)}"
            )

        # Try to optimize from result
        try:
            optimizer_result = optimizer.optimize_from_result(
                result, processed_images=processed_images, **optimizer_kwargs
            )
            scene = optimizer_result["scene"]

            # Create SceneOptimizerOutput from result
            from pyslam.scene_from_views.optimizers import SceneOptimizerOutput

            optimizer_output = SceneOptimizerOutput(
                scene=scene,
                optimizer_type=optimizer.optimizer_type,
            )

            # Extract optimized results
            extracted_output = optimizer.extract_results(
                optimizer_output, processed_images, **optimizer_kwargs
            )
            extracted = {
                "rgb_imgs": extracted_output.rgb_imgs,
                "focals": extracted_output.focals,
                "cams2world": extracted_output.cams2world,
                "pts3d": extracted_output.pts3d,
                "confs": extracted_output.confs,
            }

            # Update result with optimized data
            result.camera_poses = [
                extracted["cams2world"][i] for i in range(len(extracted["cams2world"]))
            ]
            result.intrinsics = [
                self._build_intrinsics_matrix(
                    extracted["focals"][i], extracted["rgb_imgs"][i].shape[:2]
                )
                for i in range(len(extracted["focals"]))
            ]
            result.depth_predictions = [
                self._extract_depth_from_pts3d(
                    extracted["pts3d"][i], extracted["confs"][i], extracted["cams2world"][i]
                )
                for i in range(len(extracted["pts3d"]))
            ]
            result.confidences = extracted["confs"]

            # Rebuild point clouds with optimized data
            import trimesh

            point_clouds = []
            for i, (pts, msk, img) in enumerate(
                zip(extracted["pts3d"], extracted["confs"], extracted["rgb_imgs"])
            ):
                h, w = img.shape[:2]
                pts_reshaped = pts.reshape(h, w, 3)
                mask = msk > 0  # Simple threshold
                pts_valid = pts_reshaped[mask].reshape(-1, 3)
                img_valid = img[mask].reshape(-1, 3)
                if len(pts_valid) > 0:
                    pc = trimesh.PointCloud(vertices=pts_valid, colors=img_valid)
                    point_clouds.append(pc)
                else:
                    point_clouds.append(None)
            result.point_clouds = point_clouds

        except NotImplementedError as e:
            import warnings

            warnings.warn(
                f"Optimizer {optimizer.optimizer_type} does not support post-processing from "
                f"SceneFromViewsResult: {e}. Skipping optimizer post-processing."
            )

        return result

    def _build_intrinsics_matrix(self, focal: float, image_shape: tuple) -> np.ndarray:
        """Build camera intrinsics matrix from focal length and image shape."""
        K = np.eye(3)
        K[0, 0] = focal
        K[1, 1] = focal
        K[0, 2] = image_shape[1] / 2
        K[1, 2] = image_shape[0] / 2
        return K

    def _extract_depth_from_pts3d(
        self, pts3d: np.ndarray, conf: np.ndarray, cam2world: np.ndarray
    ) -> np.ndarray:
        """Extract a camera-frame depth map from world-frame 3D points."""
        h, w = conf.shape
        return depth_from_world_points(pts3d.reshape(h, w, 3), cam2world, conf > 0)

    def preprocess_images(self, images: List[np.ndarray], **kwargs) -> List:
        """
        Preprocess images for the model.

        Args:
            images: List of input images
            **kwargs: Additional preprocessing parameters (model-specific)

        Returns:
            Preprocessed images in the format expected by the model
        """
        raise NotImplementedError("Subclasses must implement preprocess_images()")

    def infer(self, processed_images: List, **kwargs):
        """
        Run inference on preprocessed images.

        Args:
            processed_images: Preprocessed images from preprocess_images()
            **kwargs: Additional inference parameters (model-specific)

        Returns:
            Raw output from the model (format depends on the specific model)
        """
        raise NotImplementedError("Subclasses must implement infer()")

    def postprocess_results(
        self,
        raw_output,
        images: List[np.ndarray],
        processed_images: List,
        as_pointcloud: bool = True,
        **kwargs,
    ) -> SceneFromViewsResult:
        """
        Postprocess raw model output into SceneFromViewsResult.

        Args:
            raw_output: Raw output from infer()
            images: Original input images (for reference)
            processed_images: Preprocessed images used for inference
            as_pointcloud: Whether to return point cloud or mesh
            **kwargs: Additional postprocessing parameters

        Returns:
            SceneFromViewsResult: Processed results
        """
        raise NotImplementedError("Subclasses must implement postprocess_results()")

    def create_optimizer_input(
        self,
        raw_output,
        pairs: List,
        processed_images: List,
        **kwargs,
    ):
        """
        Create SceneOptimizerInput from model output.

        This method converts model-specific output into a unified SceneOptimizerInput
        structure that can be used by any scene optimizer.

        Args:
            raw_output: Raw output from infer() (format depends on the specific model)
            pairs: List of image pairs used for inference
            processed_images: Preprocessed images used for inference
            **kwargs: Additional parameters (e.g., filelist, cache_dir)

        Returns:
            SceneOptimizerInput: Unified input representation for optimizers
        """
        raise NotImplementedError("Subclasses must implement create_optimizer_input()")

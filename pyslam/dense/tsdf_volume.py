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


import numpy as np
import open3d as o3d

kBlockResolution = 16  # [voxels] side of a voxel block


class TsdfVolume:
    """
    Scalable colour TSDF volume on CPU, with the interface of Open3D's legacy ScalableTSDFVolume.

    It uses Open3D's tensor VoxelBlockGrid, because the legacy ScalableTSDFVolume of open3d 0.20.0
    allocates no voxels: integrate() succeeds, and every extracted surface is empty.
    """

    def __init__(self, voxel_length, sdf_trunc):
        self.voxel_length = float(voxel_length)
        self.sdf_trunc = float(sdf_trunc)
        self.device = o3d.core.Device("CPU:0")
        self.reset()

    def reset(self):
        float32 = o3d.core.float32
        self._grid = o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight", "color"),
            attr_dtypes=(float32, float32, float32),
            attr_channels=(1, 1, 3),
            voxel_size=self.voxel_length,
            block_resolution=kBlockResolution,
            block_count=1000,  # initial capacity, it grows when needed
            device=self.device,
        )
        self._is_empty = True

    def integrate(self, rgbd, intrinsic, extrinsic):
        """
        rgbd: o3d.geometry.RGBDImage with RGB8 colours and float32 depth in metres (0: no depth)
        intrinsic: o3d.camera.PinholeCameraIntrinsic; extrinsic: (4, 4) world-to-camera pose
        """
        depth = np.ascontiguousarray(rgbd.depth, dtype=np.float32)
        depth = np.where(np.isfinite(depth) & (depth > 0), depth, np.float32(0))
        depth_max = float(depth.max(initial=0.0))
        if depth_max <= 0:
            return  # Open3D raises an error if no voxel block is touched
        depth_max += self.sdf_trunc  # the depth is already truncated: keep all of it
        color = np.ascontiguousarray(rgbd.color, dtype=np.float32) / 255.0

        tensor, float64 = o3d.core.Tensor, o3d.core.float64
        depth = o3d.t.geometry.Image(tensor(depth, device=self.device))
        color = o3d.t.geometry.Image(tensor(color, device=self.device))
        K = tensor(np.array(intrinsic.intrinsic_matrix), dtype=float64, device=self.device)
        T = tensor(np.array(extrinsic, dtype=np.float64), dtype=float64, device=self.device)
        trunc_voxels = self.sdf_trunc / self.voxel_length
        blocks = self._grid.compute_unique_block_coordinates(
            depth, K, T, 1.0, depth_max, trunc_voxels
        )
        self._grid.integrate(blocks, depth, color, K, T, 1.0, depth_max, trunc_voxels)
        self._is_empty = False

    def extract_point_cloud(self):
        if self._is_empty:
            return o3d.geometry.PointCloud()
        return self._grid.extract_point_cloud(weight_threshold=0.0).to_legacy()

    def extract_triangle_mesh(self):
        if self._is_empty:
            return o3d.geometry.TriangleMesh()
        return self._grid.extract_triangle_mesh(weight_threshold=0.0).to_legacy()

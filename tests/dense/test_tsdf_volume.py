import numpy as np
import open3d as o3d
import pytest

from pyslam.dense.tsdf_volume import TsdfVolume

kIntrinsic = o3d.camera.PinholeCameraIntrinsic(320, 240, 260.0, 260.0, 159.5, 119.5)
kVoxel, kTrunc = 0.015, 0.04


def make_rgbd(depth, rgb=(200, 100, 50)):
    color = np.full((*depth.shape, 3), rgb, dtype=np.uint8)
    return o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(color),
        o3d.geometry.Image(depth.astype(np.float32)),
        depth_scale=1.0,
        depth_trunc=4.0,
        convert_rgb_to_intensity=False,
    )


def slanted_plane_depth(normal, offset):
    """Depth image of the plane normal . X = offset, in the camera frame."""
    v, u = np.mgrid[0:240, 0:320]
    rays = np.stack([(u - 159.5) / 260.0, (v - 119.5) / 260.0, np.ones(u.shape)], axis=-1)
    return offset / (rays @ normal)


@pytest.mark.parametrize("extract", ["extract_point_cloud", "extract_triangle_mesh"])
def test_surface_position_and_color(extract):
    normal = np.array([0.2, -0.1, 1.0]) / np.linalg.norm([0.2, -0.1, 1.0])
    a = 0.4
    Twc = np.eye(4)
    Twc[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    Twc[:3, 3] = [0.3, -0.2, 0.5]
    volume = TsdfVolume(kVoxel, kTrunc)
    for _ in range(2):
        volume.integrate(
            make_rgbd(slanted_plane_depth(normal, 1.5)), kIntrinsic, np.linalg.inv(Twc)
        )
    surface = getattr(volume, extract)()
    is_mesh = extract == "extract_triangle_mesh"
    points = np.asarray(surface.vertices if is_mesh else surface.points)
    colors = np.asarray(surface.vertex_colors if is_mesh else surface.colors)
    assert len(points) > 5000
    # in the camera frame, every point lies on the plane
    residual = ((points - Twc[:3, 3]) @ Twc[:3, :3]) @ normal - 1.5
    assert np.abs(np.median(residual)) < 1e-3
    assert np.percentile(np.abs(residual), 99) < 0.5 * kVoxel
    np.testing.assert_allclose(np.median(colors, axis=0), np.array([200, 100, 50]) / 255, atol=0.02)


def test_empty_frames_and_reset():
    volume = TsdfVolume(kVoxel, kTrunc)
    volume.integrate(make_rgbd(np.zeros((240, 320))), kIntrinsic, np.eye(4))
    volume.integrate(make_rgbd(np.full((240, 320), 9.0)), kIntrinsic, np.eye(4))  # beyond the truncation
    assert len(volume.extract_point_cloud().points) == 0
    assert len(volume.extract_triangle_mesh().vertices) == 0
    volume.integrate(make_rgbd(np.full((240, 320), 1.0)), kIntrinsic, np.eye(4))
    assert len(volume.extract_point_cloud().points) > 0
    volume.reset()
    assert len(volume.extract_point_cloud().points) == 0


def test_volume_grows_beyond_its_initial_capacity():
    volume = TsdfVolume(kVoxel, kTrunc)
    depth = np.full((240, 320), 3.5)
    counts = []
    for i in range(6):
        Tcw = np.eye(4)
        Tcw[0, 3] = -5.0 * i  # views that do not overlap
        volume.integrate(make_rgbd(depth), kIntrinsic, Tcw)
        counts.append(len(volume.extract_point_cloud().points))
    np.testing.assert_allclose(np.diff(counts), counts[0], rtol=0.05)

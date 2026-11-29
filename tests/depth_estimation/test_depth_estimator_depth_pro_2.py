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
*
* Depth Pro 2 wrapper (DepthEstimatorType.DEPTH_PRO_2).
*
* The wrapper tests replace the network with a fake model (CPU, no weights, no network). The
* inference test runs the real depthpro2-s model and needs CUDA and its checkpoint already
* downloaded; it never downloads.
"""

from functools import partial
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


def _depth_pro_2_importable():
    # depth_pro_2 lives in thirdparty/ml_depth_pro_2/src (added to sys.path by the wrapper) and
    # needs timm>=1.0.27 for its DINOv3 backbones.
    if not (ROOT / "thirdparty/ml_depth_pro_2/src/depth_pro_2").is_dir():
        return False
    try:
        import timm

        return bool(timm.list_models("vit_small_patch16_dinov3"))
    except ImportError:
        return False


if _depth_pro_2_importable():
    # also adds thirdparty/ml_depth_pro_2/src to sys.path (config_libs.yaml) and imports depth_pro_2
    from pyslam.depth_estimation import depth_estimator_depth_pro_2 as dp2
else:
    dp2 = None

requires_depth_pro_2 = unittest.skipIf(
    dp2 is None, "thirdparty/ml_depth_pro_2 or timm>=1.0.27 is not installed"
)


class FakeStream:
    def __init__(self, model, window, f_px, mode):
        self.model, self.window, self.f_px, self.mode = model, window, f_px, mode
        self.frames = 0

    def step(self, frame):
        self.frames += 1
        return [self.model.prediction(frame, self.f_px)]


class FakeModel:
    """Stands in for DepthPro2: depth 2 m everywhere but a row at infinity and a negative pixel."""

    def __init__(self, fov):
        self.fov = object() if fov else None
        self.calls = []
        self.streams = []

    def prediction(self, x, f_px):
        height, width = x.shape[-2:]
        depth = torch.full((height, width), 2.0)
        depth[0, :] = float("inf")
        depth[1, 0] = -1.0
        focal = None if f_px is None else torch.as_tensor(f_px, dtype=torch.float32)
        if focal is None and self.fov is not None:
            focal = torch.tensor(500.0)  # what the FOV head would estimate
        return {"inverse_depth": 1.0 / depth, "depth": depth, "focallength_px": focal}

    def infer(self, x, f_px=None):
        self.calls.append((tuple(x.shape), f_px))
        return self.prediction(x, f_px)

    def stream(self, window, overlap=4, f_px=None, *, mode="buffered"):
        stream = FakeStream(self, window, f_px, mode)
        self.streams.append(stream)
        return stream


@requires_depth_pro_2
class DepthPro2HelpersTest(unittest.TestCase):
    def test_images_are_converted_to_rgb_uint8(self):
        bgr = np.zeros((4, 5, 3), np.uint8)
        bgr[..., 0] = 10  # blue
        bgr[..., 2] = 200  # red
        rgb = dp2.to_rgb_uint8(bgr)
        self.assertEqual(rgb.shape, (4, 5, 3))
        self.assertEqual((rgb[0, 0, 0], rgb[0, 0, 2]), (200, 10))
        bgra = np.dstack([bgr, np.full((4, 5), 255, np.uint8)])
        np.testing.assert_array_equal(dp2.to_rgb_uint8(bgra), rgb)
        gray = np.arange(20, dtype=np.uint8).reshape(4, 5)
        for image in (gray, gray[..., None]):
            out = dp2.to_rgb_uint8(image)
            self.assertEqual(out.shape, (4, 5, 3))
            np.testing.assert_array_equal(out[..., 1], gray)
        with self.assertRaises(TypeError):
            dp2.to_rgb_uint8(np.zeros((4, 5, 3), np.float32))
        with self.assertRaises(ValueError):
            dp2.to_rgb_uint8(np.zeros((4, 5, 2), np.uint8))

    def test_model_config_loads_weights_from_the_local_checkpoints(self):
        checkpoints = (ROOT / "thirdparty/ml_depth_pro_2/checkpoints").resolve()
        for name, preset in dp2.depth_pro_2.PRESETS.items():
            with self.subTest(model=name):
                config = dp2.depth_pro_2_model_config(name, use_fov=True)
                for uri, local in ((preset.checkpoint_uri, config.checkpoint_uri),
                                   (preset.fov_checkpoint_uri, config.fov_checkpoint_uri)):
                    self.assertEqual(Path(local).resolve().parent, checkpoints)
                    self.assertEqual(Path(local).name, uri.rsplit("/", 1)[-1])
                self.assertEqual(config.backbone_preset, preset.backbone_preset)
                self.assertIsNone(dp2.depth_pro_2_model_config(name, use_fov=False).fov_checkpoint_uri)
        with self.assertRaisesRegex(ValueError, "unknown model"):
            dp2.depth_pro_2_model_config("depthpro2-xl", use_fov=False)

    def test_every_checkpoint_is_registered_for_lazy_download(self):
        from pyslam.visual_models import legacy_weights as lw

        for name in dp2.depth_pro_2.PRESETS:
            config = dp2.depth_pro_2_model_config(name, use_fov=True)
            for path in (config.checkpoint_uri, config.fov_checkpoint_uri):
                with self.subTest(path=path):
                    artifacts = lw.artifacts_for_path(path)
                    self.assertEqual(len(artifacts), 1)
                    entry = lw.legacy_artifacts()[artifacts[0]]
                    self.assertEqual(entry["url"].rsplit("/", 1)[-1], Path(path).name)
                    self.assertFalse(entry["archive"])

    def test_registered_urls_match_the_upstream_presets(self):
        # A new upstream release renames the checkpoints: the registry must follow.
        from pyslam.visual_models import legacy_weights as lw

        urls = {entry["url"] for entry in lw.legacy_artifacts().values()}
        for preset in dp2.depth_pro_2.PRESETS.values():
            self.assertIn(preset.checkpoint_uri, urls)
            self.assertIn(preset.fov_checkpoint_uri, urls)


@requires_depth_pro_2
class DepthEstimatorDepthPro2Test(unittest.TestCase):
    def make(self, camera=None, device="cpu", **kwargs):
        created = {}

        def fake_create(config, device=None, precision=None):
            created.update(config=config, device=device, precision=precision)
            model = FakeModel(fov=config.fov_checkpoint_uri is not None)
            return model, partial(dp2.depth_pro_2.model.to_normalized_tensor, device=torch.device("cpu"))

        ensured = []
        with patch.object(dp2.depth_pro_2, "create_model_and_transforms", fake_create), \
             patch("pyslam.visual_models.legacy_weights.ensure_legacy_weights", side_effect=ensured.append):
            estimator = dp2.DepthEstimatorDepthPro2(device=torch.device(device), camera=camera, **kwargs)
        return estimator, created, ensured

    def test_defaults_come_from_parameters(self):
        from pyslam.config_parameters import Parameters

        estimator, created, _ = self.make()
        self.assertEqual(estimator.model_name, Parameters.kDepthPro2ModelName)
        self.assertEqual(estimator.streaming, Parameters.kDepthPro2Streaming)
        self.assertEqual(estimator.stream_window, Parameters.kDepthPro2StreamingWindow)
        self.assertIn(Parameters.kDepthPro2ModelName, dp2.depth_pro_2.PRESETS)
        self.assertEqual(Path(created["config"].checkpoint_uri).name,
                         Path(dp2.depth_pro_2.PRESETS[Parameters.kDepthPro2ModelName].checkpoint_uri).name)

    def test_precision(self):
        _, created, _ = self.make(device="cpu", precision=torch.float16)
        self.assertEqual(created["precision"], torch.float32)  # no half-precision autocast on the CPU
        _, created, _ = self.make(device="cuda")
        self.assertEqual(created["precision"], torch.bfloat16)  # as trained
        _, created, _ = self.make(device="cuda", precision=torch.float16)
        self.assertEqual(created["precision"], torch.float16)  # the caller's choice is kept

    def test_fov_head_and_its_weights_only_without_camera(self):
        camera = SimpleNamespace(fx=535.4, width=640, height=480)
        estimator, created, ensured = self.make(camera=camera, model_name="depthpro2-s")
        self.assertIsNone(created["config"].fov_checkpoint_uri)
        self.assertEqual(ensured, [created["config"].checkpoint_uri])
        self.assertIsNone(estimator.model.fov)

        estimator, created, ensured = self.make(camera=None, model_name="depthpro2-s")
        self.assertIsNotNone(created["config"].fov_checkpoint_uri)
        self.assertEqual(ensured, [created["config"].checkpoint_uri, created["config"].fov_checkpoint_uri])

    def test_infer_passes_the_camera_focal_length_scaled_to_the_image(self):
        camera = SimpleNamespace(fx=535.4, width=640, height=480)
        estimator, _, _ = self.make(camera=camera)
        estimator.infer(np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(estimator.model.calls[-1], ((3, 480, 640), 535.4))
        estimator.infer(np.zeros((240, 320, 3), np.uint8))  # resized image: focal length scales too
        self.assertAlmostEqual(estimator.model.calls[-1][1], 535.4 / 2)
        self.assertAlmostEqual(estimator.focal_length_px, 535.4 / 2, places=3)

    def test_camera_without_focal_length_uses_the_fov_head(self):
        estimator, created, _ = self.make(camera=SimpleNamespace(fx=None, width=None, height=None))
        self.assertIsNotNone(created["config"].fov_checkpoint_uri)
        estimator.infer(np.zeros((48, 64, 3), np.uint8))
        self.assertIsNone(estimator.model.calls[-1][1])
        self.assertEqual(estimator.focal_length_px, 500.0)

    def test_infer_without_camera_uses_the_estimated_focal_length(self):
        estimator, _, _ = self.make(camera=None)
        estimator.infer(np.zeros((48, 64, 3), np.uint8))
        self.assertIsNone(estimator.model.calls[-1][1])
        self.assertEqual(estimator.focal_length_px, 500.0)

    def test_depth_is_float32_meters_with_invalid_pixels_set_to_zero(self):
        estimator, _, _ = self.make(camera=SimpleNamespace(fx=100.0, width=64, height=48))
        depth, pts3d = estimator.infer(np.zeros((48, 64), np.uint8))  # grayscale input
        self.assertIsNone(pts3d)
        self.assertEqual(depth.shape, (48, 64))
        self.assertEqual(depth.dtype, np.float32)
        self.assertTrue(np.isfinite(depth).all())
        self.assertTrue((depth[0] == 0).all())  # infinitely far (sky)
        self.assertEqual(depth[1, 0], 0)  # negative
        self.assertTrue((depth[2:] == 2.0).all())
        self.assertIs(estimator.depth_map, depth)

    def test_streaming_reuses_one_causal_stream_until_reset_or_resize(self):
        camera = SimpleNamespace(fx=100.0, width=64, height=48)
        estimator, _, _ = self.make(camera=camera, streaming=True, stream_window=8)
        image = np.zeros((48, 64, 3), np.uint8)
        for _ in range(3):
            depth, _ = estimator.infer(image)
            self.assertEqual(depth.shape, (48, 64))
        self.assertEqual(len(estimator.model.streams), 1)
        stream = estimator.model.streams[0]
        self.assertEqual((stream.mode, stream.window, stream.f_px, stream.frames), ("unbuffered", 8, 100.0, 3))
        self.assertEqual(estimator.model.calls, [])  # no single-image inference in streaming mode

        estimator.infer(np.zeros((24, 32, 3), np.uint8))  # another size: a stream takes one size
        self.assertEqual(len(estimator.model.streams), 2)
        self.assertEqual(estimator.model.streams[1].f_px, 50.0)

        estimator.reset_stream()
        estimator.infer(np.zeros((24, 32, 3), np.uint8))
        self.assertEqual(len(estimator.model.streams), 3)


class DepthEstimatorFactoryTest(unittest.TestCase):
    def test_depth_pro_2_enum_is_appended(self):
        from pyslam.depth_estimation.depth_estimator_factory import DepthEstimatorType

        self.assertEqual(DepthEstimatorType.DEPTH_PRO_2.value, 9)
        self.assertIs(DepthEstimatorType.from_string("DEPTH_PRO_2"), DepthEstimatorType.DEPTH_PRO_2)
        self.assertEqual(max(t.value for t in DepthEstimatorType), DepthEstimatorType.DEPTH_PRO_2.value)

    def test_importing_the_factory_imports_no_wrapper(self):
        import subprocess
        import sys

        code = (
            "import sys\n"
            "import pyslam.depth_estimation.depth_estimator_factory as f\n"
            "loaded = [m for m in sys.modules if m.startswith('pyslam.depth_estimation.depth_estimator_') "
            "and m != f.__name__] + [m for m in ('depth_pro', 'depth_pro_2', 'depth_anything_3', 'timm') if m in sys.modules]\n"
            "print(','.join(loaded))\n"
        )
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip().splitlines()[-1] if out.stdout.strip() else "", "")

    def test_every_type_maps_to_an_existing_wrapper_class(self):
        import ast
        from pyslam.depth_estimation import depth_estimator_factory as factory

        self.assertEqual(set(factory.kDepthEstimatorWrappers), set(factory.DepthEstimatorType))
        for depth_type, target in factory.kDepthEstimatorWrappers.items():
            with self.subTest(type=depth_type.name):
                module_name, class_name = target.split(":")
                source = ROOT / (module_name.replace(".", "/") + ".py")
                tree = ast.parse(source.read_text())  # checked without importing optional packages
                classes = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
                self.assertIn(class_name, classes)

    def build(self, depth_type, **kwargs):
        from pyslam.depth_estimation import depth_estimator_factory as factory

        created = []
        with patch.object(factory, "load_depth_estimator_class",
                          lambda t: (lambda **kw: created.append((t, kw)) or "estimator")):
            out = factory.depth_estimator_factory(depth_type, **kwargs)
        self.assertEqual(out, "estimator")
        return created

    def test_factory_builds_depth_pro_2(self):
        from pyslam.depth_estimation.depth_estimator_factory import DepthEstimatorType
        from pyslam.io.dataset_types import DatasetEnvironmentType

        created = self.build(DepthEstimatorType.DEPTH_PRO_2, device="cpu", camera="camera", min_depth=0.5,
                             max_depth=20, dataset_env_type=DatasetEnvironmentType.INDOOR, precision=torch.float16)
        self.assertEqual(created, [(DepthEstimatorType.DEPTH_PRO_2,
                                    dict(device="cpu", camera="camera", min_depth=0.5, max_depth=20,
                                         dataset_env_type=DatasetEnvironmentType.INDOOR, precision=torch.float16))])

    def test_precision_is_passed_only_to_the_wrappers_that_take_it(self):
        from pyslam.depth_estimation import depth_estimator_factory as factory

        for depth_type in factory.DepthEstimatorType:
            if depth_type == factory.DepthEstimatorType.DEPTH_CRESTEREO_MEGENGINE and sys.platform == "darwin":
                continue
            with self.subTest(type=depth_type.name):
                (_, kwargs), = self.build(depth_type)
                self.assertEqual("precision" in kwargs, depth_type in factory.kDepthEstimatorsWithPrecision)

    def test_factory_reports_a_missing_install(self):
        from pyslam.depth_estimation import depth_estimator_factory as factory

        def missing(name):
            raise ModuleNotFoundError(f"No module named {name!r}")

        with patch.object(factory.importlib, "import_module", missing):
            with self.assertRaisesRegex(factory.DepthEstimatorUnavailable, "DEPTH_PRO_2.*depth_estimator_depth_pro_2"):
                factory.depth_estimator_factory(factory.DepthEstimatorType.DEPTH_PRO_2)
        self.assertTrue(issubclass(factory.DepthEstimatorUnavailable, ImportError))

    def test_invalid_type(self):
        from pyslam.depth_estimation import depth_estimator_factory as factory

        with self.assertRaises(ValueError):
            factory.depth_estimator_factory("DEPTH_PRO_2")


def _checkpoint_present(model_name):
    if dp2 is None:
        return False
    from pyslam.visual_models import legacy_weights as lw

    path = dp2.depth_pro_2_model_config(model_name, use_fov=True)
    return all(not lw.missing_files(name)
               for uri in (path.checkpoint_uri, path.fov_checkpoint_uri)
               for name in lw.artifacts_for_path(uri))


@unittest.skipUnless(torch.cuda.is_available() and _checkpoint_present("depthpro2-s"),
                     "needs CUDA and the depthpro2-s and FOV checkpoints (python -m pyslam.visual_models legacy DEPTH_PRO_2_S DEPTH_PRO_2_FOV)")
class DepthPro2InferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cv2

        cls.image = cv2.resize(cv2.imread(str(ROOT / "thirdparty/ml_depth_pro_2/assets/example.jpg")), (480, 360))
        with patch.dict(os.environ, {"PYSLAM_OFFLINE": "1"}):
            cls.estimator = dp2.DepthEstimatorDepthPro2(camera=None, model_name="depthpro2-s")

    @classmethod
    def tearDownClass(cls):
        del cls.estimator
        torch.cuda.empty_cache()

    def test_outdoor_photo(self):
        depth, _ = self.estimator.infer(self.image)
        self.assertEqual(depth.shape, self.image.shape[:2])
        self.assertTrue(np.isfinite(depth).all())
        # the upper part is mostly sky (invalid), the bottom rows are pavement a few meters away
        self.assertGreater(np.mean(depth[:60] == 0), 0.8)
        ground = depth[-20:]
        self.assertTrue((ground > 0).all())
        self.assertTrue(1.0 < np.median(ground) < 10.0)
        # the FOV head estimates the focal length of the 480 px wide image
        self.assertTrue(200 < self.estimator.focal_length_px < 1000)

    def test_streaming_matches_single_image_on_the_first_frame(self):
        self.estimator.streaming = True
        try:
            self.estimator.reset_stream()
            first, _ = self.estimator.infer(self.image)
            second, _ = self.estimator.infer(self.image)
        finally:
            self.estimator.streaming = False
            self.estimator.reset_stream()
        single, _ = self.estimator.infer(self.image)
        valid = (first > 0) & (single > 0)
        # the first frame of a stream attends only itself, like a single image
        self.assertLess(np.median(np.abs(first[valid] - single[valid]) / single[valid]), 0.02)
        self.assertEqual(second.shape, first.shape)


if __name__ == "__main__":
    unittest.main()

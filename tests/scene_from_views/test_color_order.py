"""
The images of pySLAM are BGR (OpenCV). The models below were trained on RGB: check that they get RGB,
and that the images come back in BGR. The networks are replaced by stubs (no weights, no GPU).
"""

import unittest

import numpy as np

import pyslam.config as config

from pyslam.utilities.dust3r import Dust3rImagePreprocessor


def make_blue_bgr_image(h=480, w=640):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[..., 0] = 255  # blue, in BGR
    return img


class TestDust3rPreprocessorColorOrder(unittest.TestCase):
    def _channels(self, **kwargs):
        proc = Dust3rImagePreprocessor(inference_size=512, verbose=False, **kwargs)
        img = proc.preprocess_images([make_blue_bgr_image()])[0]["img"][0]  # (3, h, w) in [-1, 1]
        return [float(c.mean()) for c in img]

    def test_bgr_input_is_converted(self):
        np.testing.assert_allclose(self._channels(input_is_bgr=True), [-1, -1, 1], atol=1e-6)

    def test_default_leaves_the_channels_alone(self):
        np.testing.assert_allclose(self._channels(), [1, -1, -1], atol=1e-6)


class TestDepthAnythingV3ColorOrder(unittest.TestCase):
    def test_scene_from_views_wrapper(self):
        try:
            from pyslam.scene_from_views.scene_from_views_depth_anything_v3 import (
                SceneFromViewsDepthAnythingV3,
            )
        except ImportError as e:
            self.skipTest(f"Depth Anything V3 is not available: {e}")
        wrapper = object.__new__(SceneFromViewsDepthAnythingV3)  # no weights
        wrapper.filter_depth = False
        img = make_blue_bgr_image(8, 10)
        rgb = wrapper.preprocess_images([img])[0]
        np.testing.assert_array_equal(rgb[0, 0], [0, 0, 255])
        np.testing.assert_array_equal(img[0, 0], [255, 0, 0])  # the input is not modified

        class Prediction:
            processed_images = rgb[None]
            depth = np.ones((1, 8, 10), dtype=np.float32)
            extrinsics = np.eye(4)[None, :3]
            intrinsics = np.array([[[10.0, 0, 5], [0, 10.0, 4], [0, 0, 1]]])
            conf = None

        result = wrapper.postprocess_results(Prediction, [img], [rgb])
        np.testing.assert_array_equal(result.processed_images[0][0, 0], [255, 0, 0])


class TestDepthEstimatorsColorOrder(unittest.TestCase):
    def test_bgr_to_rgb(self):
        from pyslam.depth_estimation.depth_estimator_base import bgr_to_rgb

        np.testing.assert_array_equal(bgr_to_rgb(make_blue_bgr_image(4, 4))[0, 0], [0, 0, 255])
        gray = np.zeros((4, 4), dtype=np.uint8)
        self.assertIs(bgr_to_rgb(gray), gray)
        self.assertIsNone(bgr_to_rgb(None))


if __name__ == "__main__":
    unittest.main()

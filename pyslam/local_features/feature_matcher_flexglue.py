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

FlexGlue keypoint matcher (Lindenberger et al., "FlexGlue: Sparse-to-Dense Feature Matching
and Visual Disambiguation", 2026), https://github.com/cvg/FlexGlue.

FlexGlue does not match descriptors: a DINOv3 ConvNeXt-B encodes each image into a stride-8
feature map, a transformer refines both maps jointly, and each keypoint of one image is mapped
to a point of the other. With keypoints in both images (sparse=True), the matches are the
mutual nearest neighbors of keypoints and predicted points. Here it plays the role of
LightGlue: the detector (ALIKED, SuperPoint, ORB2, ...) still provides keypoints and
descriptors, which pyslam keeps for map-point projection search and loop closure; FlexGlue
only replaces the pairwise matcher. The detector's descriptors are not read by FlexGlue.

Integration details:
- code: cvg/FlexGlue (MIT) at a pinned commit, loaded from its source snapshot (no pip
  install, as RoMa); weights: flexglue.pth (v0.1 release), SHA-256 registered in
  verified_weights.json and passed to FlexGlue as a local path (FlexGlue never downloads).
  The weights contain the DINOv3 ConvNeXt-B backbone under the DINOv3 License (see
  legacy_sources.json); the matcher and descriptor heads are MIT.
- coordinates: pyslam/OpenCV keypoints have pixel centers at integers; FlexGlue uses the
  corner convention (pixel centers at i + 0.5). Keypoints are shifted by +0.5 on input.
- resize: aspect-preserving, both sides multiples of 32 (FlexGlue's own int resize floors the
  short side: KITTI 1241x376 would become 512x128 instead of 512x160).
- color: pyslam frames are BGR (cv2.imread); they are converted to RGB for DINOv3.
- dense features are cached per image (bounded LRU keyed on the image pixel buffer, validated
  by a pixel-sample fingerprint): local mapping matches a keyframe against many covisible
  keyframes, and the encoder is the expensive part.
"""

import sys
import threading
from collections import OrderedDict

import cv2
import numpy as np
import torch

from pyslam.config_parameters import Parameters
from pyslam.utilities.logging import Printer

from .feature_matcher import (FeatureMatcher, FeatureMatcherTypes, FeatureMatchingResult, MatcherUtils,
                              kDefaultRatioTest)
from .feature_types import FeatureDescriptorTypes, FeatureDetectorTypes

kVerbose = False

# cvg/FlexGlue, "Never exit after layer 1 (#18)", 2026-11-10.
kFlexGlueRepo = "cvg/FlexGlue:99920296d082c9405ebfd612d674efe288e74881"
kFlexGlueWeights = "FLEXGLUE_V0_1"  # verified_weights.json entry of flexglue.pth (v0.1 release)
kFlexGlueDivisibleBy = 32  # DINOv3 ConvNeXt stride
kFlexGlueKeypointShift = 0.5  # OpenCV pixel-center convention -> FlexGlue corner convention
kFlexGluePadOffset = -1.0e4  # padded keypoints of a batch: far outside, never a nearest neighbor

# Preset keyword arguments forwarded to FlexGlueMatcher (other preset keys are ignored).
kFlexGlueOptions = ("n_layers", "long_side", "filter_threshold", "max_distance_px", "min_covisibility",
                    "mp", "feature_cache_size", "bgr_input", "use_compile", "batch_chunk", "device")


def flexglue_options(kwargs):
    """FlexGlue matcher options from a tracker preset."""
    return {key: kwargs[key] for key in kFlexGlueOptions if key in kwargs}


def flexglue_resized_shape(height, width, long_side, divisible_by=kFlexGlueDivisibleBy):
    """Aspect-preserving descriptor input (h', w'): long side = long_side, both sides rounded to
    multiples of divisible_by (at least divisible_by). The aspect error is at most one step."""
    scale = float(long_side) / max(height, width)
    side = lambda x: max(divisible_by, int(round(x * scale / divisible_by)) * divisible_by)  # noqa: E731
    return side(height), side(width)


def keypoints_to_array(kps):
    """(N, 2) float32 array from cv2.KeyPoint lists or point arrays."""
    if isinstance(kps, np.ndarray) and kps.dtype != object:
        return np.ascontiguousarray(kps, dtype=np.float32).reshape(-1, 2)
    if kps is None or len(kps) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    return np.ascontiguousarray(cv2.KeyPoint.convert(list(kps)), dtype=np.float32).reshape(-1, 2)


def _import_flexglue():
    """Import the pinned flexglue package without installing it."""
    from pyslam.loop_closing.global_feature_torchhub import github_snapshot

    root = github_snapshot(kFlexGlueRepo)
    if root not in sys.path:
        sys.path.append(root)  # appended: "flexglue" is a unique top-level name
    from flexglue import FlexGlue

    return FlexGlue


def _flexglue_weights_path():
    from pyslam.visual_models.weights import resolve_registered_weights

    # A download is allowed (as torch.hub would do), unless PYSLAM_OFFLINE is set.
    return str(resolve_registered_weights(kFlexGlueWeights, allow_download=True))


def _image_key(img):
    """Key of the pixel buffer of an image array: (data pointer, shape, strides, dtype).
    The C++ core passes each keyframe image to Python as a new zero-copy array per call, so the
    array object (id) changes while the buffer stays the same."""
    return (img.__array_interface__["data"][0], img.shape, img.strides, img.dtype.str)


def _image_fingerprint(img):
    """Hash of a ~64x64 pixel sample: rejects a buffer reused by another image (after a
    keyframe is freed, another image can be allocated at the same address)."""
    h, w = img.shape[:2]
    sample = img[:: max(1, h // 64), :: max(1, w // 64)]
    return hash(np.ascontiguousarray(sample).tobytes())


def _release_host_memory():
    """Return freed host memory to the OS (glibc keeps freed heap pages otherwise)."""
    import gc

    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            import ctypes

            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass


class _FeatureCache:
    """Bounded LRU of per-image dense features, keyed on the image pixel buffer (_image_key) and
    validated by a pixel-sample fingerprint (_image_fingerprint). Works for the Python core
    (Frame.img arrays) and the C++ core (new zero-copy arrays over the keyframe's cv::Mat)."""

    def __init__(self, capacity):
        self.capacity = int(capacity)
        self._entries = OrderedDict()  # _image_key(img) -> (fingerprint, value)
        self._lock = threading.RLock()

    def __len__(self):
        return len(self._entries)

    def get(self, img):
        if self.capacity <= 0:
            return None
        key = _image_key(img)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if entry[0] != _image_fingerprint(img):  # another image in a reused buffer
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return entry[1]

    def put(self, img, value):
        if self.capacity <= 0:
            return
        key = _image_key(img)
        with self._lock:
            self._entries[key] = (_image_fingerprint(img), value)
            self._entries.move_to_end(key)
            while len(self._entries) > self.capacity:
                self._entries.popitem(last=False)

    def clear(self):
        with self._lock:
            self._entries.clear()


class FlexGlueMatcher(FeatureMatcher):
    """FlexGlue sparse matching of the keypoints of two images (descriptors are not used)."""

    def __init__(
        self,
        norm_type=cv2.NORM_L2,
        cross_check=False,
        ratio_test=kDefaultRatioTest,
        matcher_type=FeatureMatcherTypes.FLEXGLUE,
        detector_type=FeatureDetectorTypes.NONE,
        descriptor_type=FeatureDescriptorTypes.NONE,
        n_layers=9,  # transformer layers (0..9); fewer layers are linearly faster
        long_side=512,  # long side of the descriptor input (FlexGlue is trained at 512)
        filter_threshold=0.1,  # min match confidence
        max_distance_px=3.0,  # max mutual-NN distance, pixels of the descriptor input
        min_covisibility=0.0,  # invalidate all matches of a pair below this covisibility score
        mp="float16",  # transformer dtype: float16, bfloat16 or None (fp32); fp32 on CPU
        feature_cache_size=None,  # images whose dense features are kept (None: Parameters)
        bgr_input=True,  # pyslam frames are BGR (cv2.imread)
        use_compile=None,  # torch.compile FlexGlue (None: Parameters.kTorchCompile)
        batch_chunk=8,  # pairs per batched forward in match_frames_batch
        device=None,
        **kwargs,
    ):
        super().__init__(
            norm_type=norm_type,
            cross_check=cross_check,
            ratio_test=ratio_test,
            matcher_type=matcher_type,
            detector_type=detector_type,
            descriptor_type=descriptor_type,
        )
        self.torch_device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        if self.torch_device.type != "cuda":
            mp = None  # float16/bfloat16 autocast is meant for CUDA
        self.long_side = int(long_side)
        if self.long_side <= 0 or self.long_side % kFlexGlueDivisibleBy:
            raise ValueError(f"FlexGlue: long_side must be a positive multiple of {kFlexGlueDivisibleBy}")
        self.bgr_input = bool(bgr_input)
        self.batch_chunk = max(1, int(batch_chunk))
        self.batched_frame_matching = Parameters.kFlexGlueBatchedMatching  # see compute_frame_matches
        self.match_conf = dict(filter_threshold=float(filter_threshold), max_distance_px=float(max_distance_px),
                               min_covisibility=float(min_covisibility))
        FlexGlue = _import_flexglue()
        weights = _flexglue_weights_path()
        # Parameters are created on the device: no CPU copy of the 0.5 GB model is made.
        with torch.device(self.torch_device):
            self.matcher = FlexGlue(weights=weights, n_layers=int(n_layers), mp=mp, describe=True, refine=False,
                                    **self.match_conf).eval()
        _release_host_memory()  # the two CPU state dicts loaded by FlexGlue (about 1 GB otherwise kept)
        if feature_cache_size is None:
            feature_cache_size = Parameters.kFlexGlueFeatureCacheSize
        self.feature_cache = _FeatureCache(feature_cache_size)
        self._lock = threading.RLock()  # one model instance is shared by tracking and local mapping
        if use_compile is None:
            use_compile = Parameters.kTorchCompile
        if use_compile and self.torch_device.type == "cuda":
            try:
                self.matcher.compile(mode="default", static_lengths=(512, 1024, 2048, 4096))
                print("FlexGlue: torch.compile enabled (static lengths up to 4096)")
            except Exception as exc:
                Printer.orange(f"FlexGlue: torch.compile unavailable ({exc}); using eager mode")
        self.last_covisibility_score = None
        self.matcher_name = "FlexGlueFeatureMatcher"
        Printer.green(f"matcher: {self.matcher_name} ({self.torch_device}, n_layers: {n_layers}, "
                      f"long side: {self.long_side})")

    # ---- dense features ----------------------------------------------------------------
    def _image_tensor(self, img):
        if img.ndim == 2:
            img = np.repeat(img[:, :, None], 3, axis=2)
        elif img.shape[2] == 4:
            img = img[:, :, :3]
        if self.bgr_input and img.ndim == 3:
            img = img[:, :, ::-1]
        tensor = torch.from_numpy(np.ascontiguousarray(img)).to(self.torch_device, non_blocking=True)
        return tensor.permute(2, 0, 1)[None].float().div_(255.0)

    def describe(self, img):
        """Dense FlexGlue features of an image: {"features": (1, 256, h' / 8, w' / 8), "image_size": (1, 2) w, h}.
        Cached per image buffer (see _FeatureCache)."""
        cached = self.feature_cache.get(img)
        if cached is not None:
            return cached
        h, w = img.shape[:2]
        resize = flexglue_resized_shape(h, w, self.long_side)
        with torch.inference_mode():
            described = self.matcher.descriptor({"image": self._image_tensor(img)}, resize=resize)
        value = {"features": described["features"], "image_size": described["image_size"]}
        self.feature_cache.put(img, value)
        return value

    def _keypoints_tensor(self, pts):
        return torch.from_numpy(pts + np.float32(kFlexGlueKeypointShift)).to(self.torch_device)[None]

    # ---- matching ----------------------------------------------------------------------
    def _match_impl(
        self, result, img1, img2, des1, des2, kps1, kps2, ratio_test, row_matching, max_disparity, data
    ):
        if img2 is None:
            img2 = img1
        pts1, pts2 = keypoints_to_array(kps1), keypoints_to_array(kps2)
        if img1 is None or len(pts1) == 0 or len(pts2) == 0:
            result.idxs1 = np.array([], dtype=np.int32)
            result.idxs2 = np.array([], dtype=np.int32)
            return result
        with self._lock:
            d0 = dict(self.describe(img1), keypoints=self._keypoints_tensor(pts1))
            d1 = dict(self.describe(img2), keypoints=self._keypoints_tensor(pts2))
            with torch.inference_mode():
                pred = self.matcher.match(d0, d1, sparse=True)
            matches0 = pred["matches0"][0]
            valid = matches0 > -1
            idxs1 = torch.nonzero(valid)[:, 0].cpu().numpy().astype(np.int32)
            idxs2 = matches0[valid].cpu().numpy().astype(np.int32)
            self.last_covisibility_score = float(pred["covisibility_score"][0])
        result.idxs1, result.idxs2 = idxs1, idxs2
        if row_matching:
            result.idxs1, result.idxs2 = MatcherUtils.filterNonRowMatches(
                pts1, result.idxs1, pts2, result.idxs2, max_disparity=max_disparity
            )
        if kVerbose:
            print(f"FlexGlue: #matches: {len(result.idxs1)}, covisibility: {self.last_covisibility_score:.3f}")
        return result

    def match_frames_batch(self, img1, des1, kps1, others, chunk=None):
        """Match one frame against several, `others` = [(img2, des2, kps2), ...], in batched
        FlexGlue passes (compute_frame_matches, Parameters.kFlexGlueBatchedMatching).
        Keypoint sets are padded far outside the image: padded points are invalid (outside the
        border) and too far to be anyone's nearest neighbor, so the matches equal the per-pair ones
        up to floating-point differences. Pairs whose feature maps differ in size from the first
        frame's are matched one by one. Returns [(idxs1, idxs2), ...]."""
        chunk = self.batch_chunk if chunk is None else max(1, int(chunk))
        empty = (np.array([], dtype=np.int32), np.array([], dtype=np.int32))
        pts1 = keypoints_to_array(kps1)
        results = [empty] * len(others)
        if img1 is None or len(pts1) == 0:
            return results
        with self._lock:
            first = self.describe(img1)
            batchable = []
            for k, (img2, _des2, kps2) in enumerate(others):
                pts2 = keypoints_to_array(kps2)
                if len(pts2) == 0:
                    continue
                second = self.describe(img2 if img2 is not None else img1)
                if second["features"].shape != first["features"].shape:
                    match = self._match_impl(FeatureMatchingResult(), img1, img2, None, None, pts1, pts2,
                                             None, False, None, None)
                    results[k] = (match.idxs1, match.idxs2)
                    continue
                batchable.append((k, second, pts2))
            for start in range(0, len(batchable), chunk):
                part = batchable[start : start + chunk]
                n = max(len(pts2) for _, _, pts2 in part)
                kpts1 = self._keypoints_tensor(pts1).expand(len(part), -1, -1)
                kpts2 = torch.full((len(part), n, 2), kFlexGluePadOffset, device=self.torch_device)
                for b, (_, _, pts2) in enumerate(part):
                    kpts2[b, : len(pts2)] = self._keypoints_tensor(pts2)[0]
                d0 = {"features": first["features"].expand(len(part), -1, -1, -1),
                      "image_size": first["image_size"].expand(len(part), -1), "keypoints": kpts1}
                d1 = {"features": torch.cat([second["features"] for _, second, _ in part]),
                      "image_size": torch.cat([second["image_size"] for _, second, _ in part]),
                      "keypoints": kpts2}
                with torch.inference_mode():
                    matches0 = self.matcher.match(d0, d1, sparse=True)["matches0"].cpu().numpy()
                for b, (k, _, pts2) in enumerate(part):
                    m = matches0[b]
                    valid = (m > -1) & (m < len(pts2))
                    results[k] = (np.nonzero(valid)[0].astype(np.int32), m[valid].astype(np.int32))
        return results

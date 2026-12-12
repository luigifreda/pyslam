# Visual Features, Matchers and Loop-Closure Descriptors

This page describes how pySLAM manages its visual models: the local features (detectors and descriptors) used by tracking and mapping, the matchers that associate them across images, and the global descriptors used for loop closure. It covers how to select a method, how classic and learned models are loaded, how to install model weights, the runtime and acceleration options, and the model catalog used to inspect every integration.

<!-- TOC -->

- [Visual Features, Matchers and Loop-Closure Descriptors](#visual-features-matchers-and-loop-closure-descriptors)
  - [Overview](#overview)
  - [Quick start](#quick-start)
  - [How classic and learned features are managed](#how-classic-and-learned-features-are-managed)
  - [Keypoint coordinate convention](#keypoint-coordinate-convention)
  - [Local features](#local-features)
    - [DeDoDe v2](#dedode-v2)
    - [RDD](#rdd)
  - [Matchers](#matchers)
    - [Keypoint matcher: FlexGlue](#keypoint-matcher-flexglue)
    - [Detector-free matchers: RoMa and tiny-RoMa](#detector-free-matchers-roma-and-tiny-roma)
  - [Loop-closure descriptors](#loop-closure-descriptors)
  - [Runtime performance](#runtime-performance)
    - [Lazy imports and heap tuning](#lazy-imports-and-heap-tuning)
    - [Persistent inference threads](#persistent-inference-threads)
    - [Vectorized keypoint conversion](#vectorized-keypoint-conversion)
  - [Optional accelerations](#optional-accelerations)
  - [Installing models](#installing-models)
  - [Model catalog and inspection tools](#model-catalog-and-inspection-tools)
  - [Adding a new method](#adding-a-new-method)
  - [Evaluated and not integrated](#evaluated-and-not-integrated)
  - [Validation and benchmarking (developer notes)](#validation-and-benchmarking-developer-notes)
  - [Model catalog](#model-catalog)

<!-- /TOC -->

## Overview

pySLAM groups its visual models in three kinds, which mirror the three kinds of the [model catalog](#model-catalog):

| Kind | Role | Classic methods | Learned methods | Selected with |
| --- | --- | --- | --- | --- |
| Local feature (`local_feature`) | detect keypoints and compute one descriptor per keypoint | ORB, ORB2, SIFT, ROOT_SIFT, SURF, AKAZE, KAZE, BRISK, FAST, Shi-Tomasi, ... (OpenCV and ORB-SLAM2 extractors) | SuperPoint, ALIKED, DISK, XFeat, R2D2, D2-Net, KeyNet, DeDoDe v2, RDD, ... | `FeatureTrackerConfigs` |
| Pair matcher (`pair_matcher`) | associate the features of two images | brute force (BF), FLANN, LK optical flow | XFeat, LightGlue, FlexGlue; detector-free LoFTR, MASt3R, RoMa, tiny-RoMa | the `tracker_type` of a `FeatureTrackerConfigs` preset |
| Global descriptor (`global_descriptor`) | describe a whole image for loop detection | bags of words and aggregations of local descriptors (DBoW2, DBoW3, OBIndex2, iBoW, VLAD), SAD | NetVLAD, CosPlace, EigenPlaces, MegaLoc, SALAD, BoQ, ... | `LoopDetectorConfigs` |

Speeds reported on this page are measured on an RTX A3000 laptop GPU.

## Quick start

Select a preset in `main_slam.py` / `main_vo.py` or in `config.yaml`:

```python
from pyslam.local_features.feature_tracker_configs import FeatureTrackerConfigs
from pyslam.loop_closing.loop_detector_configs import LoopDetectorConfigs

feature_tracker_config = FeatureTrackerConfigs.RDD        # or ORB2, SIFT, ALIKED, DEDODE, ...
loop_detection_config = LoopDetectorConfigs.SALAD         # or BOQ, MEGALOC, DBOW3, ...
```

Models integrated through pinned sources can be prefetched once; otherwise they are fetched on first use (see [Installing models](#installing-models)):

```bash
./scripts/install_visual_model.sh            # all self-installing models
./scripts/install_visual_model.sh RDD SALAD  # selected models
```

Detector-free matchers (RoMa, tiny-RoMa, LoFTR, MASt3R) return matched keypoints without per-keypoint descriptors, so they are meant for `main_vo.py`, `main_feature_matching.py`, initialization and verification, not for the descriptor-based map of `main_slam.py` (see the warning in `feature_tracker_configs.py`).

## How classic and learned features are managed

In short: a preset names a detector, a descriptor and a matcher; the `FeatureManager` builds the detector and the descriptor; classic ones come straight from OpenCV, learned ones are imported only when selected. Both expose the same `detect` / `compute` / `detectAndCompute` interface and return OpenCV keypoints plus a descriptor array, so the rest of the pipeline does not need to know which kind it is using.

<p align="center">
<img src="./images/shared/feature_management.png" alt="Classic and Learned Feature Management"  />
</p>

1. A `FeatureTrackerConfigs` preset is a plain dictionary (`detector_type`, `descriptor_type`, `num_features`, `num_levels`, `tracker_type`, ...). `feature_tracker_factory` turns it into a `FeatureTracker`, which owns a `FeatureManager` and a `FeatureMatcher`.
2. `FeatureManager` ([feature_manager.py](../pyslam/local_features/feature_manager.py)) chooses the extractor from `detector_type` and `descriptor_type`, and takes its class from the [model registry](#model-catalog-and-inspection-tools) (`load_constructor()`):
   - **Classic features** are created with the OpenCV factory functions of the locally built OpenCV (`cv2.ORB_create`, `cv2.SIFT_create`, `cv2.xfeatures2d.*`, ...). A few have small pyslam wrappers: `ORB2` (the ORB-SLAM2 extractor, compiled C++), `ROOT_SIFT` and Shi-Tomasi. Multi-scale detection uses each method's own pyramid or pyslam's `PyramidAdaptor`, and `BlockAdaptor` can spread keypoints over image tiles.
   - **Learned features** are pyslam wrappers deriving from `BaseFeature2D` ([feature_base.py](../pyslam/local_features/feature_base.py)), one file per method (`feature_superpoint.py`, `feature_aliked.py`, `feature_dedode.py`, `feature_rdd.py`, ...). The wrapper module, and with it torch, TensorFlow, kornia or the vendor repository, is imported the first time the feature is selected. Each wrapper loads its network and weights, converts the image to the network's input, and converts the network output back to `cv2.KeyPoint` arrays and float descriptors in original image coordinates. Torch-based detectors run on a long-lived inference thread (`PersistentThreadAdaptor`).
3. `FeatureInfo` ([feature_types.py](../pyslam/local_features/feature_types.py)) exposes, per descriptor, the norm (Hamming for binary descriptors such as ORB, L2 for float descriptors such as SIFT and the learned ones) and the calibrated `max_descriptor_distance` used by the SLAM front end. Its tables are built from the registry.
4. The `FeatureMatcher` matches descriptors: BF and FLANN work with classic and learned descriptors alike (using the norm from `FeatureInfo`); XFeat and LightGlue are learned matchers for their own features; FlexGlue matches the keypoints of any detector from the two images (it does not read the descriptors, which pyslam still uses for map-point search and loop closure). Detector-free matchers (LoFTR, MASt3R, RoMa, tiny-RoMa) compute matches directly from the two images; one `DetectorFreeFeatureTracker` drives all of them. Its presets set `detector_type` and `descriptor_type` to `NONE`, so the tracker's `FeatureManager` loads no network and `detectAndCompute()` returns `(None, None)`.
5. Loop closure follows the same split: classic loop detectors aggregate the local descriptors of a keyframe into a bag of words (DBoW2/DBoW3, iBoW, OBIndex2) or a VLAD vector, while learned VPR detectors compute one global descriptor per image with a network, in the loop-detecting process.

The [`pyslam.visual_models`](#model-catalog-and-inspection-tools) catalog describes all these integrations (constructor, capabilities, descriptor metric, dependency group, license and weights) without importing any of them. It is the single source of truth: the `FeatureManager` resolves its classes from it, `FeatureInfo` is built from it, and the installer and the tests read it. Its classes are shown in the diagram of [Model catalog and inspection tools](#model-catalog-and-inspection-tools).

## Keypoint coordinate convention

pySLAM keypoints use the OpenCV convention, consistent with the camera calibration: pixel centers are at integer coordinates. The frame measurements are the `cv2.KeyPoint` coordinates as they are, which are undistorted and unprojected with `(u - cx) / fx` (Python `PinholeCamera` and the C++ camera model), as in ORB-SLAM2. The corresponding pixel footprint is [-0.5, W - 0.5) x [-0.5, H - 0.5), although the camera visibility checks use [0, W) x [0, H) (as ORB-SLAM2's image bounds do). Wrappers whose upstream code uses the corner convention (pixel centers at i + 0.5, as in COLMAP, kornia's DeDoDe and romatch) convert their outputs to OpenCV coordinates with sub-pixel precision, and a matcher that reads keypoints receives them in its own convention.

An offset that is inconsistent with the intrinsics biases the reconstructed rays, triangulation and reprojection residuals. Stereo disparities are biased when the left and right offsets differ; a common offset cancels in uL - uR, though it still moves the rays. In pySLAM (as in ORB-SLAM2) the stereo sub-pixel refinement takes the left patch at round(uL) and finds uR by correlation on the image grid, so uR is in OpenCV coordinates whatever the detector's offset is: an offset of the left keypoints goes into the disparity, hence into depth and scale. Translation-only correspondence tests cannot reveal a shared constant offset (q + d = (p + d) + t); maps with rotation or scaling can (residual (I - A) d).

| Method | Upstream output | Conversion in pySLAM |
| --- | --- | --- |
| OpenCV features (ORB, SIFT, ...), ORB2, ALIKED, DISK, RDD, LightGlue-SIFT | OpenCV coordinates | none |
| SuperPoint | integer heatmap indices, where the descriptors are also sampled (OpenCV coordinates) | none (a former +0.5 px shift was removed) |
| XFeat | sub-pixel points on the input resized to multiples of 32, rescaled with x * s | kept sub-pixel (a former `int()` truncation was removed), exact rescaling (x + 0.5) * s - 0.5 |
| DeDoDe v2 (kornia) | corner convention | -0.5 px |
| Key.Net, KeyNet-AffNet-HardNet (kornia) | integer score-map indices at full resolution, x * s on the pyramid levels | kept sub-pixel (a former `int()` truncation, -0.5 px on average for the pyramid levels, was removed) |
| RoMa, tiny-RoMa (romatch `to_pixel_coordinates`) | corner convention | -0.5 px |
| all detector-free matchers (`DetectorFreeMatcher`) | points on the resized input | (x + 0.5) * s - 0.5 to the original image; matches are kept inside the pixel footprint |
| FlexGlue (input keypoints) | expects the corner convention | +0.5 px on input |

Pyramid levels are mapped back with `x * s` by ORB-SLAM2's extractor (ORB2), `PyramidAdaptor` and kornia's KeyNet, where an image resized with half-pixel sampling would need (x + 0.5) * s - 0.5. This approximation (0.5 * (s - 1) px, about 0.1 px at level 1 and 1.3 px at level 7 of a 1.2 pyramid) is kept as in ORB-SLAM2: it is below the level's localization uncertainty, which grows with the scale (sigma = sigma0 * s).

How the conventions were verified:

- Detectors: an image and its 180-degree rotation are detected, the second set is mapped back with (x, y) -> (W - 1 - x, H - 1 - y), and the median offset of mutual nearest keypoints is measured: 0 for OpenCV coordinates, +1 px for a half-pixel offset. Before -> after the fixes: SuperPoint +1.000 -> 0.000, DeDoDe +1.000 -> 0.000 (OpenCV ORB control: 0.000). XFeat and KeyNet are not rotation equivariant enough for this test (few mutual keypoints: 126 of 2000 for XFeat, 10 of 530 full-resolution KeyNet keypoints), and ALIKED's padding makes it unreliable; their conversions were checked in the code.
- Matchers: a pair related by a 2x zoom is matched and the residual against the known affine map is measured (a half-pixel offset gives -0.5 px). RoMa after the fix: +0.05/-0.03 px. tiny-RoMa is noisier (+0.27/-0.20 px), after the same -0.5 px correction.
- The LoFTR and MASt3R outputs were not audited separately; they share the corrected resized-to-original mapping.

Effect in SLAM (ATE RMSE, mean of 3 runs of 150 frames, C++ core, GPU, SAD loop detector; "before" restores the old conversions in every SLAM process):

| Preset | KITTI stereo, before -> after | TUM RGB-D, before -> after |
| --- | --- | --- |
| `SUPERPOINT` | 1.121 -> 0.499 m | did not initialize in either run (see below) |
| `LIGHTGLUE` (SuperPoint) | 1.145 -> 0.537 m | did not initialize in either run (see below) |
| `DEDODE` | 0.891 -> 0.595 m | 7.3 -> 7.4 mm |
| `XFEAT` | 0.588 -> 0.491 m | 12.2 -> 9.2 mm |
| `KEYNETAFFNETHARDNET` | 0.411 -> 0.428 m | 10.3 -> 9.1 mm |

The run-to-run spread is 0.01-0.05 m on KITTI and 1-4 mm on TUM. The large KITTI gains come from the stereo disparity bias described above. KeyNet is slightly worse on KITTI; its full-resolution keypoints were already integer, and only its pyramid-level keypoints moved.

SuperPoint and LightGlue did not initialize on TUM with either conversion: the SuperPoint frontend's detection threshold (`conf_thresh` 0.015, the MagicLeap demo default) left about 350 keypoints per frame, below the 500 that the stereo/RGB-D initializer needs (`kInitializerNumMinFeaturesStereo`). It is now 0.001 (about 700 keypoints on TUM), so the `num_features` budget limits the keypoints, as in LightGlue's SuperPoint. Afterwards (2 runs): TUM `SUPERPOINT` 9.9/9.3 mm, `LIGHTGLUE` 10.3/10.2 mm, `FLEXGLUE_SUPERPOINT` 9.1/7.8 mm, all initialized; KITTI `SUPERPOINT` 0.475/0.465 m, `LIGHTGLUE` 0.530/0.540 m. On KITTI the extraction now fills its budget (2000 per image, `FeatureTrackerConfig.nFeatures`; about 1050 at 0.015), and the 150-frame runs take about 1.4-2x longer: lower `nFeatures` in the settings to trade accuracy back for speed. Evidence: `sequence-superpoint-threshold-gpu.json`. Evidence: `benchmarking/benchmarks/visual_models/sequence-keypoint-conventions-ab-gpu.json`.

Consequences: SuperPoint, DeDoDe and RoMa/tiny-RoMa keypoints move by half a pixel, XFeat and KeyNet keypoints by up to 1 px, so golden outputs and baselines recorded before the change differ for these presets. Regression tests: `tests/local_features/test_keypoint_conventions.py` (conversions with fake models, the SuperPoint rotation test on a real image). Details: [fixes ledger](../benchmarking/benchmarks/visual_models/fixes-ledger.md).

## Local features

Classic features need no model download. Learned features need their network weights, which are fetched on first use or by the model installer. A full list of the supported detectors and descriptors is in the [README](../README.md#supported-local-features), and the [model catalog](#model-catalog) table lists every local feature with its dependency group.

The detector and descriptor types are defined in [feature_types.py](../pyslam/local_features/feature_types.py), and ready-made combinations are in `FeatureTrackerConfigs` ([feature_tracker_configs.py](../pyslam/local_features/feature_tracker_configs.py)). They fall into four groups:

- Detectors only (paired with a separate descriptor or with the LK tracker): FAST, AGAST, GFTT, Shi-Tomasi, MSER, MSD, STAR/CenSurE, Harris-Laplace.
- Classic detector-descriptors (OpenCV, no download): ORB, ORB2 (ORB-SLAM2 extractor), SIFT, RootSIFT, SURF (nonfree), BRISK, KAZE, AKAZE, and SIFT configured for LightGlue (`LIGHTGLUESIFT`).
- Descriptors only, computed on the keypoints of any detector (for example `ORB2_FREAK`, `ORB2_BEBLID`, `ORB2_HARDNET`): FREAK, BEBLID, BoostDesc, DAISY, LATCH, LUCID, VGG, TFeat, HardNet, GeoDesc, SOSNet, L2-Net, Log-polar.
- Learned detector-descriptors: SuperPoint, D2-Net, DELF, ContextDesc, LF-Net, R2D2, Key.Net (with HardNet), KeyNet-AffNet-HardNet (kornia), DISK, ALIKED, XFeat, DeDoDe v2 and RDD.

The two subsections below cover DeDoDe v2 and RDD, the most recent additions.

The DeDoDe v2 and RDD presets produce 2000 keypoints (the preset's `num_features`) with L2-normalized 256-D float descriptors, so they work with pyslam's BF/FLANN matchers, the descriptor-distance thresholds of the SLAM front end and the VPR loop detectors. Their `max_descriptor_distance` values were calibrated with the `main_feature_matching.py` rule (3 x sigma-MAD of matched descriptor distances) on 12 TUM/KITTI/EuRoC frame pairs.

### DeDoDe v2

`FeatureTrackerConfigs.DEDODE` uses the DeDoDe v2 detector (`L-C4-v2`: better under rotation, less keypoint clustering) and the DeDoDe `B` descriptor through kornia ([feature_dedode.py](../pyslam/local_features/feature_dedode.py)), so no extra package is needed. Keypoints are the deterministic top-k of the detector score map. `max_descriptor_distance` = 1.76. Code: kornia (Apache-2.0); method and weights: Parskatt/DeDoDe (MIT).

| Preset (GPU, 60-frame smoke) | KITTI stereo track ms | TUM RGB-D track ms | TUM ATE |
| --- | --- | --- | --- |
| DEDODE | 536 | 159 | 4.8 mm |
| ALIKED | 90 | 45 | 5.3 mm |

DeDoDe is accurate but heavy: extraction alone takes about 115 ms at 640x480 and 185 ms at 1241x376 (fp16 is already used internally). Like ALIKED, it does not initialize within the 60-frame EuRoC smoke run, while ORB2 does.

### RDD

`FeatureTrackerConfigs.RDD` uses RDD (Chen et al., CVPR 2025, `xtcpete/rdd`, Apache-2.0), a deformable-transformer detector and descriptor ([feature_rdd.py](../pyslam/local_features/feature_rdd.py)). The pinned source snapshot is loaded under a private module name (its own package is named `src`), so nothing is pip-installed. Multi-scale deformable attention runs in pure PyTorch unless the optional CUDA op is compiled. The weights (`weights/rdd.pth`, retrained by the authors after their data-leakage fix) come from the authors' Google Drive folder and are verified by SHA-256 before loading. `max_descriptor_distance` = 1.41.

On the calibration pairs RDD returns 338-678 ratio-test matches per KITTI pair (DeDoDe: 211-359) with a mean MAGSAC inlier rate of 0.86. Extraction takes about 290 ms at 640x480 and 410 ms at 1241x376. All RDD extractors on a device share one model and one inference thread (two stereo instances ran out of GPU memory at KITTI resolution). SLAM smoke runs (60 frames, C++ core): TUM 305 ms/frame, ATE 5.4 mm; KITTI stereo 968 ms/frame, ATE 0.195 m with all rows accepted. It is the most accurate learned preset on the KITTI smoke run.

## Matchers

`feature_matcher_factory` ([feature_matcher.py](../pyslam/local_features/feature_matcher.py)) creates one `FeatureMatcher` subclass per `matcher_type`; each implements `_match_impl()`, and BF/FLANN are implemented in the base class. Descriptor-based matchers (BF, FLANN, XFeat, LightGlue) match the descriptors produced by the `FeatureManager`; the keypoint matcher FlexGlue matches the `FeatureManager`'s keypoints through the two images; detector-free matchers (LoFTR, MASt3R, RoMa, tiny-RoMa) take two images and return matched keypoints directly. A list of supported matchers is in the [README](../README.md#supported-matchers).

### Keypoint matcher: FlexGlue

FlexGlue (Lindenberger et al., "FlexGlue: Sparse-to-Dense Feature Matching and Visual Disambiguation", 2026, `cvg/FlexGlue`) does not match descriptors. A DINOv3 ConvNeXt-B encodes each image into a stride-8 feature map, a transformer refines both maps jointly, and each keypoint of one image is mapped to a point of the other. With keypoints in both images, the matches are the mutual nearest neighbors of keypoints and predicted points (FlexGlue's `sparse=True` mode). In pyslam it takes the role of LightGlue: the detector still provides keypoints and descriptors, and only the pairwise matcher changes ([feature_matcher_flexglue.py](../pyslam/local_features/feature_matcher_flexglue.py)). Since the descriptors are kept, FlexGlue works with the descriptor-based map of `main_slam.py` (projection search, fusion, BoW and VPR loop closure), unlike the detector-free matchers.

| Preset | Keypoints and descriptors | Notes |
| --- | --- | --- |
| `FLEXGLUE_ALIKED` | ALIKED | the detector used in FlexGlue's examples |
| `FLEXGLUE_SUPERPOINT` | SuperPoint | |
| `FLEXGLUE_ORB2` | ORB2 (8 levels) | ORB descriptors kept for DBoW2/DBoW3 loop closure |

Any other `detector_type`/`descriptor_type` pair can be combined with `tracker_type=FeatureTrackerTypes.FLEXGLUE`. Preset keys forwarded to `FlexGlueMatcher`: `n_layers` (0-9, default 9; fewer layers are linearly faster), `long_side` (descriptor input, default 512 as in training), `filter_threshold` (0.1), `max_distance_px` (3.0, in descriptor-input pixels), `min_covisibility` (0.0: off), `mp` (`"float16"`, `"bfloat16"` or `None`), `feature_cache_size`, `bgr_input` (True), `use_compile`, `batch_chunk` (8) and `device`.

Integration details:

- Code: `cvg/FlexGlue` at a pinned commit, loaded from its source snapshot (pure PyTorch, nothing pip-installed). Weights: `flexglue.pth` (567 MB, v0.1 release), verified by SHA-256 and passed to FlexGlue as a local file; FlexGlue never downloads anything itself. Prefetch with `./scripts/install_visual_model.sh FLEXGLUE`.
- Coordinates: FlexGlue uses the corner convention (pixel centers at i + 0.5), so pySLAM keypoints are shifted by +0.5 px on input and its matches are returned as indices into the original keypoints (see [Keypoint coordinate convention](#keypoint-coordinate-convention)).
- Resolution: the images are resized with their aspect ratio preserved, both sides rounded to multiples of 32 (KITTI 1241x376 -> 512x160 at `long_side=512`). FlexGlue's default squashes to 512x512, and its own long-side resize floors the short side (KITTI -> 512x128).
- Color: pyslam frames are BGR (`cv2.imread`) and are converted to RGB for DINOv3 (`bgr_input=False` for RGB sources).
- Feature cache: the dense features of the last `PYSLAM_FLEXGLUE_FEATURE_CACHE` images (default 64, about 1-4 MB each on the device; 0 disables it) are kept. Local mapping matches each new keyframe against many covisible keyframes, so without the cache every pair would re-encode both images. The cache is keyed on the image pixel buffer (pointer, shape, strides, dtype) and validated by a pixel-sample fingerprint, so it also hits for the new zero-copy arrays the C++ core passes at every call.
- Batching: `compute_frame_matches` (Python-core local mapping, relocalization, direct loop closing) matches a keyframe against its candidates in batched forwards (`PYSLAM_FLEXGLUE_BATCHED`, default on: FlexGlue has no adaptive pruning, so the matches equal the per-pair ones up to floating-point ties). The C++ core calls the matcher per pair, with the cache.
- `FlexGlueMatcher.last_covisibility_score` holds FlexGlue's covisibility score of the last pair (the probability that both images show the same place), which can reject look-alike pairs (`min_covisibility`).
- Memory: the model is built directly on the target device and the freed host heap is returned to the OS (`malloc_trim`), so loading it leaves about 0.15 GiB of host memory instead of 1.2 GiB.
- License: the code is MIT. The weights contain the DINOv3 ConvNeXt-B backbone under the DINOv3 License: redistribution only together with the license, publications must acknowledge DINOv3, and ITAR, military and other trade-controlled end uses are excluded. The matcher and descriptor heads are MIT.

Measured on an RTX A3000 laptop GPU that was thermally throttled (84-88 °C), so the times are indicative only. Pairs from `data/test_data`, with the same detector keypoints for both matchers: 4 KITTI pairs (three temporal pairs with growing baseline and one stereo pair), 3 TUM office pairs with growing baseline, and 3 `churchill` pairs with ground-truth homographies. Precision is the MAGSAC fundamental-matrix inlier rate at 1 px, or the fraction of matches within 3 px of the ground-truth homography. Time is per pair with the dense features of both images cached (an uncached image adds about 20 ms at KITTI size and 50 ms at TUM size).

| Preset | KITTI precision | TUM precision | Homography precision | Pair ms (KITTI / TUM) | Peak GPU |
| --- | --- | --- | --- | --- | --- |
| LightGlue, ALIKED (`LIGHTGLUE_ALIKED`) | 0.910 | 0.615 | 0.929 | 7 / 6 | 0.2-0.4 GB |
| `FLEXGLUE_ALIKED` | 0.896 | 0.847 | 0.954 | 43 / 129 | 0.7-0.8 GB |
| `FLEXGLUE_ALIKED`, `n_layers=5` | 0.889 | 0.823 | 0.953 | 36 / 76 | 0.6 GB |
| `FLEXGLUE_ALIKED`, `n_layers=3` | 0.868 | 0.761 | 0.927 | 27 / 73 | 0.5-0.6 GB |
| `FLEXGLUE_ALIKED`, `long_side=640` | 0.927 | 0.902 | 0.960 | 83 / 340 | 0.7-0.8 GB |
| LightGlue, SuperPoint (`LIGHTGLUE`) | 0.833 | 0.507 | 0.836 | 11 / 14 | 0.1-0.2 GB |
| `FLEXGLUE_SUPERPOINT` | 0.838 | 0.759 | 0.878 | 56 / 192 | 0.7-0.8 GB |
| `FLEXGLUE_ORB2` | 0.788 | 0.816 | 0.884 | 81 / 240 | 0.7-0.8 GB |

FlexGlue gains most where LightGlue is weak: on the TUM pairs the precision rises from 0.62 to 0.85 with ALIKED and from 0.51 to 0.76 with SuperPoint; on the widest-baseline TUM pair it goes from 0.35 to 0.79. On KITTI both are equivalent. It is 6-21x slower than LightGlue per pair. Batched matching returned the same matches as per-pair matching for ALIKED and SuperPoint (about 99% for ORB2) and was 0-37% faster, but slower with `n_layers=5`.

SLAM smoke runs (60 frames, GPU, SAD loop detector, all rows accepted, no tracking loss), ATE RMSE:

| Preset | KITTI stereo, C++ core | KITTI stereo, Python core | TUM RGB-D, C++ core | TUM RGB-D, Python core |
| --- | --- | --- | --- | --- |
| `LIGHTGLUE_ALIKED` | 0.219 m | 0.256 m | 5.4 mm | 6.3 mm |
| `FLEXGLUE_ALIKED` | 0.237 m | 0.239 m | 6.6 mm | 7.0 mm |

Short runs on easy sequences do not show FlexGlue's pair-level advantage; they show that the integration works with both cores. KITTI stereo builds two matcher instances (left and right trackers), as with LightGlue. Evidence: `benchmarking/benchmarks/visual_models/pair-flexglue-gpu.json` and `sequence-smoke-flexglue-gpu.json`.

### Detector-free matchers: RoMa and tiny-RoMa

`FeatureTrackerConfigs.ROMA` and `FeatureTrackerConfigs.TINY_ROMA` are dense matchers from `Parskatt/RoMa` (MIT), loaded from a pinned source snapshot without installing `romatch` (`loguru` is routed to `logging` if absent; the optional `fused-local-corr` CUDA extension is not used). tiny-RoMa uses pyslam's vendored XFeat network instead of fetching it from torch.hub; RoMa downloads DINOv2 ViT-L/14 (1.2 GB) once.

Both are built on `DetectorFreeMatcher` ([feature_matcher_detector_free.py](../pyslam/local_features/feature_matcher_detector_free.py)), the shared base for detector-free matchers: aspect-preserving resizing, sub-pixel keypoints in original image coordinates, confidence and bounds filtering, a match cap (`max_num_matches`, default `kNumFeatures`), optional MAGSAC filtering, row filtering for rectified stereo, and the usual `FeatureMatchingResult` with `cv2.KeyPoint` arrays.

| Matcher | Error on a known shift (real TUM frame) | Pair time | Peak GPU |
| --- | --- | --- | --- |
| RoMa | median 0.03-0.05 px, 100% < 1 px | 1.0-1.2 s | 4.3 GB |
| tiny-RoMa | median 0.42-0.44 px, 85-89% < 1 px | 25-31 ms | 0.3-0.4 GB |

Matches are sampled from the dense certainty map with `torch.multinomial` (as upstream), so outputs vary from run to run. The shift test above cannot detect a constant offset; romatch's corner-convention coordinates are converted as described in [Keypoint coordinate convention](#keypoint-coordinate-convention).

## Loop-closure descriptors

`LoopDetectorConfigs` ([loop_detector_configs.py](../pyslam/loop_closing/loop_detector_configs.py)) selects a global descriptor type (`GlobalDescriptorType`) and, for the aggregation-based detectors, the local-descriptor aggregation and its vocabulary. The presets fall into two families.

**Aggregation of local descriptors.** These detectors build the image descriptor from a set of local descriptors (`LocalDescriptorAggregationType`). By default they reuse the front-end keypoint descriptors, so they cost little extra computation but depend on the front-end feature type. The `_INDEPENDENT` variants extract their own ORB2 features instead, so they work with any front end.

| Preset | Aggregation | Local descriptors | Vocabulary |
| --- | --- | --- | --- |
| `DBOW2`, `DBOW2_INDEPENDENT` | Bag of binary words (DBoW2) | ORB | ORB vocabulary (downloaded) |
| `DBOW3`, `DBOW3_INDEPENDENT` | Bag of words (DBoW3) | Front end or ORB2 | ORB vocabulary (downloaded) |
| `VLAD`, `VLAD_INDEPENDENT` | Vector of Locally Aggregated Descriptors | Front end or ORB2 | ORB vocabulary (downloaded) |
| `OBINDEX2` | Online binary image index | Front end, binarized if needed | Built incrementally |
| `IBOW`, `IBOW_INDEPENDENT` | Incremental bags of binary words, on OBIndex2 | Front end or ORB2, binarized if needed | Built incrementally |

A prebuilt vocabulary must match the local descriptor type, so with the shipped ORB vocabularies `DBOW2`, `DBOW3` and `VLAD` need an ORB-like front end, or their `_INDEPENDENT` variant.

**Global descriptors computed from the image.** These detectors compute one descriptor per image with their own model, independently of the front-end features, and need no vocabulary.

| Preset | Method |
| --- | --- |
| `SAD` | Sum of Absolute Differences on a downsampled image (no learning) |
| `ALEXNET` | AlexNet conv3 features |
| `HDC_DELF` | DELF local features aggregated with Hyperdimensional Computing, all inside the extractor |
| `NETVLAD` | NetVLAD (Patch-NetVLAD extractor) |
| `COSPLACE` | CosPlace (ResNet-50, 2048-d) |
| `EIGENPLACES` | EigenPlaces (ResNet-50, 2048-d) |
| `MEGALOC` | MegaLoc (DINOv2) |
| `SALAD` | DINOv2 + optimal-transport aggregation |
| `BOQ` | DINOv2 + Bag-of-Queries aggregation |

Several of these models aggregate features internally (HDC over DELF, NetVLAD, SALAD, BoQ), but that aggregation is part of the extractor: what pyslam receives is a single image-level vector. `HDC_DELF` and `ALEXNET` are too slow to keep up with SLAM; test them with [example_loop_detecting_process.py](../examples/loopclosing/example_loop_detecting_process.py).

The image-based (VPR) detectors derive from `LoopDetectorVprBase` ([loop_detector_vpr.py](../pyslam/loop_closing/loop_detector_vpr.py)), need no vocabulary and run in the loop-detecting process. SAD, AlexNet, HDC-DELF, NetVLAD, CosPlace and EigenPlaces come from the extractors in [thirdparty/vpr](../thirdparty/vpr/feature_extraction); CosPlace and EigenPlaces load their models from torch.hub without a pinned commit. MegaLoc is loaded by [global_feature_megaloc.py](../pyslam/loop_closing/global_feature_megaloc.py) from torch.hub, also without a pinned commit. SALAD and BoQ use [global_feature_torchhub.py](../pyslam/loop_closing/global_feature_torchhub.py), one extractor for torch.hub models pinned to an upstream commit. The three DINOv2-based models compare as follows:

| Model | Preset | Source | Descriptor | License | GPU ms/frame |
| --- | --- | --- | --- | --- | --- |
| SALAD | `LoopDetectorConfigs.SALAD` | `serizba/salad@6aede13a` (pinned), release v1.0.0 | 8448 | GPL-3.0 | 36 |
| BoQ (DINOv2) | `LoopDetectorConfigs.BOQ` | `amaralibey/Bag-of-Queries@1a4965ea` (pinned), release v1.0 | 12288 | MIT | 38 |
| MegaLoc | `LoopDetectorConfigs.MEGALOC` | `gmberton/MegaLoc` (not pinned) | 8448 | MIT | 106 |

On TUM `long_office_household`, nearby frames score 0.82-0.90 (SALAD) and 0.69-0.84 (BoQ) cosine similarity, against 0.05-0.43 for distant places. Both pass headless ORB2 SLAM smoke runs on TUM and KITTI.

SALAD's own hub entry point imports its PyTorch Lightning training wrapper (and through it wandb, which fails with the pinned protobuf). pyslam therefore builds SALAD's backbone and aggregator from the pinned source, with the two needed files loaded under private module names, and loads the released checkpoint with `strict=True`.

## Runtime performance

The mechanisms below are active by default. They keep keypoints, descriptors and matches bit-identical for the deterministic presets (checked on golden outputs for SIFT, XFeat, SuperPoint+LightGlue, ALIKED+LightGlue and LoFTR, on CPU and GPU).

### Lazy imports and heap tuning

`feature_manager.py` does not import its learned/vendor wrappers (SuperPoint, DISK, ALIKED, R2D2, the TensorFlow models, ...) when the module is imported: each wrapper is imported the first time a feature manager needs it. `feature_matcher.py` likewise imports kornia, XFeat, LightGlue and the MASt3R preprocessing only in the matcher that uses them. OpenCV features (SIFT, ORB, AKAZE, ...) and ORB2 come from the locally built OpenCV and the compiled ORB-SLAM2 extractor.

Compared with importing all wrappers eagerly, importing the feature stack takes ~0.3 s instead of ~4 s (TensorFlow, Keras, torch, kornia and LightGlue are not loaded unless used). In the CPU pair benchmark, process startup is ~1.4 s instead of ~7.3 s and peak RSS ~0.7-0.8 GB instead of ~1.46 GB. Full 60-frame SLAM smoke runs finish 4-34% faster, with about 0.9 GiB less memory per run.

OpenCV and numpy free tens of MB of image buffers per frame (SIFT at 640x480 releases ~70 MB per call). With glibc's default thresholds, that memory is returned to the kernel and page-faulted back on the next frame (~17k minor page faults per SIFT call, ~10% of its time). `pyslam/config.py` therefore sets the allocator thresholds explicitly once per process ([malloc_tuning.py](../pyslam/utilities/malloc_tuning.py): 128 MB trim threshold, 32 MB mmap threshold; Linux/glibc only). Overrides: `PYSLAM_MALLOC_TUNING=0`, `PYSLAM_MALLOC_TRIM_MB`, `PYSLAM_MALLOC_MMAP_MB`.

### Persistent inference threads

Stereo frames are extracted on threads created per frame (in the Python `Frame` and in the C++ core). PyTorch keeps part of its CUDA state per thread (e.g. cuDNN execution-plan caches), so a network called from a new thread rebuilds it on every call: at KITTI resolution, DeDoDe would take 2.8 s instead of 175 ms and ALIKED 45 ms instead of 20 ms per image. Torch-based learned detectors therefore run on one long-lived thread each ([persistent_thread.py](../pyslam/utilities/persistent_thread.py), `PersistentThreadAdaptor` in `feature_manager_adaptors.py`), with identical outputs. KITTI stereo median tracking (C++ core, GPU), per-frame threads -> persistent thread: ALIKED 197 -> 90 ms, XFeat 116-140 -> 95-97 ms, SuperPoint+LightGlue 119 -> 115 ms; TUM RGB-D is unaffected. Disable with `PYSLAM_PERSISTENT_THREAD=0`.

### Vectorized keypoint conversion

ALIKED keypoints are built with `cv2.KeyPoint.convert` instead of a Python loop: identical attributes, about 3x faster for 2000 keypoints.

## Optional accelerations

These options are **off by default**. They are enabled per run with environment variables (or the corresponding `Parameters` fields in `pyslam/config_parameters.py`). Their results can differ slightly from the default path; the differences are documented here and are accepted when enabling them.

| Option | Enable | What it does | Measured effect (RTX A3000) | Differences |
| --- | --- | --- | --- | --- |
| GPU nearest-neighbour matcher | `PYSLAM_GPU_NN_MATCHER=1` | BF/FLANN matching of float (L2) descriptors on the GPU, with the same one-to-one ratio-test semantics as the default C++ path | 5-10x faster per pair: ALIKED 4.4 -> 0.9 ms, DeDoDe 19.9 -> 2.1 ms | identical matches on all tested pairs; rounding can flip rare near-ties; exact instead of approximate when replacing FLANN |
| Batched LightGlue | `PYSLAM_LIGHTGLUE_BATCHED=1` | matches one keyframe against all candidate keyframes of `compute_frame_matches` in one masked forward | no speedup here: 10-20% slower than per-pair (pyslam's LightGlue has only 2 layers; masked attention cannot use the fused flash kernel) | no adaptive early stopping/pruning; 11 of 12 test pairs identical, one differed by 1 of 592 matches |
| torch.compile | `PYSLAM_TORCH_COMPILE=1` (backend: `PYSLAM_TORCH_COMPILE_BACKEND=inductor` or `tensorrt`) | compiles the SuperPoint, XFeat and ALIKED networks, LightGlue and FlexGlue (upstream static-length compile) | no benefit here: extraction within ±5%, LightGlue matching 7.8 -> 11.3 ms (padding); 4-16 s compile at first call | 99.3-99.9% of keypoints identical (order can change); LightGlue pruning disabled |

SLAM smoke runs with each option enabled (60 frames, GPU): GPU NN matcher with ALIKED on KITTI stereo, all rows accepted, ATE 0.257 m (default 0.256 m), median tracking 74 ms (default 90 ms); batched LightGlue with SuperPoint on KITTI (Python core), all rows accepted, ATE 0.232 m; torch.compile with ALIKED on TUM, all rows accepted, ATE 5.4 mm, tracking 41 ms (default 45 ms). Evidence: `benchmarking/benchmarks/visual_models/sequence-smoke-optional-accelerations-gpu.json`.

Notes:

- torch.compile's inductor backend starts parallel compile workers; set `TORCHINDUCTOR_COMPILE_THREADS=1` to limit their memory (one smoke run exceeded 13 GB aggregate RSS without it).
- The GPU matcher applies wherever the Python `FeatureMatcher` matches float descriptors: initialization, relocalization, loop closing, `main_feature_matching.py` and the Python core. The C++ core's internal projection/triangulation matching is not affected.
- Batched LightGlue applies to `compute_frame_matches` (Python-core local mapping, relocalization, direct loop closing). The C++ core's local mapping matches pairs natively.
- Batched FlexGlue matching is on by default (`PYSLAM_FLEXGLUE_BATCHED=0` disables it), see [Keypoint matcher: FlexGlue](#keypoint-matcher-flexglue).
- The TensorRT backend requires `torch_tensorrt`, which is not installed by pyslam; without it the option prints a warning and runs uncompiled. Any compilation failure also falls back to eager mode for the rest of the run.

## Installing models

Classic features need no installation beyond the standard build. Most learned integrations are installed by the standard installers (`install_all*.sh`, `install_thirdparty.sh`, git submodules, pip pins), whose behavior is protected by `tests/local_features/test_visual_model_contract.py`. Models integrated through pinned sources (DeDoDe, RDD, FlexGlue, RoMa, tiny-RoMa, SALAD, BoQ, MegaLoc, LoFTR weights) are installed by the registry:

```bash
./scripts/install_visual_model.sh --list          # self-installing models and their groups
./scripts/install_visual_model.sh                 # all of them
./scripts/install_visual_model.sh ROMA SALAD      # selected models (other registered names are reported with their installer)
./scripts/install_visual_model.sh --group vpr     # a group (members installed by the standard installers are reported)
./scripts/install_visual_model.sh --dry-run       # plan and cache status only
python -m pyslam.visual_models check --artifacts  # per-artifact cache status (no download)
```

Installing a model constructs it once on the CPU with downloads allowed. This fetches the pinned source snapshot and all checkpoints (including indirect ones such as DINOv2) into the standard caches (`$TORCH_HOME/hub`, the Hugging Face cache). Each registered SHA-256 is then verified, and the command fails if one is missing or mismatched. No package is installed and no pin changes. Afterwards the models also run offline (`PYSLAM_OFFLINE=1`).

### Weights of the thirdparty integrations (downloaded on first use)

The installers clone, patch and build the thirdparty integrations (d2net, contextdesc, LF-Net, GeoDesc, DELF, Depth Pro, Depth Pro 2, Depth Anything V2, RAFT-Stereo, CREStereo, MASt3R, MV-DUSt3R, EOV-Seg, Detic) but no longer download their weights (~43 GB in total). A wrapper downloads the weights it needs the first time it is constructed, verifies the SHA-256 of every file against [legacy_weights.json](../pyslam/visual_models/legacy_weights.json) and stores them at the usual `thirdparty/...` paths, so existing installs keep working unchanged. With `PYSLAM_OFFLINE=1` a missing file raises an error instead of downloading.

```bash
./scripts/install_visual_model.sh --legacy --list           # artifacts, sizes and whether they are present
./scripts/install_visual_model.sh --legacy MAST3R DETIC     # prefetch selected artifacts
./scripts/install_visual_model.sh --legacy --all            # prefetch everything (~43 GB)
./scripts/install_visual_model.sh --legacy --verify         # full SHA-256 check of the present files
PYSLAM_PREFETCH_MODELS=1 ./install_all.sh                   # prefetch everything at the end of the install
```

## Model catalog and inspection tools

`pyslam.visual_models` is a registry of every integration (local features, pair matchers, global descriptors) with its wrapper, dependency group, capabilities (e.g. per-keypoint descriptors), source revision, license notes and checksum-pinned weights. Importing it loads no inference framework.

<p align="center">
<img src="./images/shared/visual_model_catalog.png" alt="Visual Model Catalog"  />
</p>

The diagram shows the registry (`ModelSpec` records), the factory that imports a model's class on first use, the installer, the weight resolver and the command-line tool. The [system overview](./system_overview.md#visual-model-catalog) describes each block.

```bash
python -m pyslam.visual_models check                       # all models
python -m pyslam.visual_models check SUPERPOINT
python -m pyslam.visual_models check LOFTR --kind pair_matcher
python -m pyslam.visual_models check --group vpr --device cuda
python -m pyslam.visual_models table                       # regenerates the table at the end of this page
python -m pyslam.visual_models prefetch LOFTR_OUTDOOR      # fetch one registered artifact into the resolver cache
```

`check` inspects metadata and files; it does not run a model or download weights. `pyslam.visual_models.weights.WeightResolver` resolves checksum-pinned artifacts (Hugging Face files pinned to a commit, torch.hub checkpoints, HTTPS mirrors) with an offline mode (`PYSLAM_OFFLINE=1`, `HF_HUB_OFFLINE=1`), a cache override (`PYSLAM_MODELS_DIR`), locking and atomic publication. Wrappers not listed among the self-installing models load their weights with their own code.

## Adding a new method

1. Review the upstream code and weight licenses separately. Record an immutable source revision and checksum-pinned weight sources.
2. Implement the wrapper on the existing interfaces: `BaseFeature2D` (local features), `FeatureMatcher` or `DetectorFreeMatcher` (matchers), `LoopDetectorVprBase` / `GlobalFeatureTorchHub` (global descriptors). Keep aspect ratio, original pixel coordinates, descriptor dtype/norm and feature limits; run torch inference through `PersistentThread` when it may be called from per-frame threads.
3. Append enum values (never renumber), add the preset and the registry spec in `pyslam/visual_models/model_registry.py`: its class, its descriptor metric in `_DESCRIPTOR_METRIC` (calibrate `max_descriptor_distance`; `FeatureInfo` is built from it), `_JOINT` if only its own detector computes the descriptor, and its prefetch arguments in `_SELF_INSTALLING` if it downloads pinned code or weights. Then add its options branch in `FeatureManager`.
4. Add output-contract and equivalence tests, and record pair timings and SLAM smoke runs.
5. Regenerate the table below and update the README, TeX document and install docs.

## Evaluated and not integrated

- **EfficientLoFTR via transformers 5.24**: the port returns coarse-grid matches only (its first fine-matching stage gathers along the wrong tensor dimension), and pairs are misordered under general shifts. kornia LoFTR is accurate on the same test.
- **LiftFeat** (`lyp-deeplearning/LiftFeat`): the repository has no license, so its code and weights cannot be used by pyslam.

## Validation and benchmarking (developer notes)

The tools live in [`benchmarking/`](../benchmarking/README.md):

```bash
python benchmarking/inventory_visual_models.py --output /tmp/visual-inventory.json
python benchmarking/benchmark_visual_models.py --presets ORB2 SIFT XFEAT --sizes kitti tum euroc \
  --cores cpp python --device cpu --iterations 20 --warmup 3 --threads 1 \
  --golden-dir /tmp/visual-golden-before --output /tmp/visual-before.json
# repeat after a change with identical options on the same machine, then:
python benchmarking/compare_benchmarks.py /tmp/visual-before.json /tmp/visual-after.json
python benchmarking/compare_visual_model_outputs.py /tmp/visual-golden-before/ORB2-tum-cpp-cpu.npz /tmp/visual-golden-after/ORB2-tum-cpp-cpu.npz
python benchmarking/benchmark_visual_slam.py --presets ORB2 --loop-presets DBOW3 SAD --frames 60 --output /tmp/visual-slam-smoke.json
```

- `benchmark_visual_models.py` runs pair micro-benchmarks per preset, resolution, core and device in isolated offline worker processes. It records median/p95 times, matches, synthetic inliers, peak memory, import/model-load times, golden outputs (`--golden-dir`), whether outputs are deterministic across repeated calls, and optional cProfile files.
- `compare_benchmarks.py` is the regression gate (exit 0 pass, 1 regression, 2 incomplete). Tolerances: per-frame times and fps 3% (`--tolerance`), import/model-load 10% (`--startup-tolerance`), peak memory 2% (`--memory-tolerance`). Counts must be exact for deterministic cases and within 3% (`--count-tolerance`) for non-deterministic ones (e.g. ORB2's default extractor, RoMa sampling).
- `benchmark_visual_slam.py` runs bounded headless `main_slam.py` cases on the datasets in `config.yaml` and records tracking timings, ATE, accepted trajectory rows, memory and artifacts. `--profile-dir` profiles every process.
- The enum/`FeatureInfo` contract is append-only: recorded names and values must not change and new members must use larger values (saved maps and the C++ core depend on them).
- Evidence files are in [`benchmarking/benchmarks/visual_models/`](../benchmarking/benchmarks/visual_models/), with the [fixes ledger](../benchmarking/benchmarks/visual_models/fixes-ledger.md).

## Model catalog

The License column summarizes the licenses of each model's upstream code and weights, as recorded in [`legacy_sources.json`](../pyslam/visual_models/legacy_sources.json) (with the license files in `thirdparty/` as evidence). Check them before any commercial use or redistribution: SuperPoint, R2D2, LF-Net and MASt3R are restricted to non-commercial or research use, ContextDesc, SOSNet and the L2-Net weights come from repositories without a license, and SURF is a patented algorithm. SuperPoint's terms also apply when it is paired with LightGlue.

<!-- BEGIN GENERATED VISUAL MODEL TABLE -->
| Model | Kind | Per-keypoint descriptors | Group | License |
| --- | --- | --- | --- | --- |
| AGAST | local_feature | no | core | Apache-2.0 (OpenCV >= 4.5 and opencv_contrib) |
| AKAZE | local_feature | yes | core | Apache-2.0 (OpenCV >= 4.5 and opencv_contrib) |
| ALIKED | local_feature | yes | core | code Apache-2.0 (cvg/LightGlue); ALIKED weights BSD-3-Clause (Shiaoming/ALIKED) |
| BEBLID | local_feature | yes | core | Apache-2.0 (OpenCV >= 4.5 and opencv_contrib) |
| BOOST_DESC | local_feature | yes | core | Apache-2.0 (OpenCV >= 4.5 and opencv_contrib) |
| BRISK | local_feature | yes | core | Apache-2.0 (OpenCV >= 4.5 and opencv_contrib) |
| CONTEXTDESC | local_feature | yes | tf_models | no license in the upstream repository (lzx551402/contextdesc): all rights reserved |
| D2NET | local_feature | yes | core | BSD-3-Clause-Clear (mihaidusmanu/d2-net) |
| DAISY | local_feature | yes | core | Apache-2.0 (OpenCV >= 4.5 and opencv_contrib) |
| DEDODE | local_feature | yes | core | code Apache-2.0 (kornia); method and weights MIT (Parskatt/DeDoDe) |
| DELF | local_feature | yes | tf_models | Apache-2.0 (tensorflow/models, DELF) |
| DISK | local_feature | yes | core | GPL-3.0 (cvlab-epfl/disk) |
| FAST | local_feature | no | core | Apache-2.0 (OpenCV >= 4.5 and opencv_contrib) |
| FREAK | local_feature | yes | core | Apache-2.0 (OpenCV >= 4.5 and opencv_contrib) |
| GEODESC | local_feature | yes | tf_models | MIT (lzx551402/geodesc) |
| GFTT | local_feature | no | core | Apache-2.0 (OpenCV >= 4.5 and opencv_contrib) |
| HARDNET | local_feature | yes | core | MIT (DagnyT/hardnet) |
| HL | local_feature | no | core | Apache-2.0 (OpenCV >= 4.5 and opencv_contrib) |
| KAZE | local_feature | yes | core | Apache-2.0 (OpenCV >= 4.5 and opencv_contrib) |
| KEYNET | local_feature | yes | tf_models | BSD-3-Clause-Clear (axelBarroso/Key.Net) |
| KEYNETAFFNETHARDNET | local_feature | yes | core | code Apache-2.0 (kornia); weights: Key.Net BSD-3-Clause-Clear, AffNet MIT, HardNet MIT |
| L2NET | local_feature | yes | core | port code Apache-2.0 (vcg-uvic/image-matching-benchmark-baselines); L2-Net weights: no license in the upstream repository (yuruntian/L2-Net) |
| LATCH | local_feature | yes | core | Apache-2.0 (OpenCV >= 4.5 and opencv_contrib) |
| LFNET | local_feature | yes | tf_models | research and evaluation only; commercial use needs written approval from EPFL and UVic (vcg-uvic/lf-net-release) |
| LIGHTGLUESIFT | local_feature | yes | core | code and weights Apache-2.0 (cvg/LightGlue); SIFT from OpenCV (Apache-2.0) |
| LOGPOLAR | local_feature | yes | core | Apache-2.0 (cvlab-epfl/log-polar-descriptors) |
| LUCID | local_feature | yes | core | Apache-2.0 (OpenCV >= 4.5 and opencv_contrib) |
| MSD | local_feature | no | core | Apache-2.0 (OpenCV >= 4.5 and opencv_contrib) |
| MSER | local_feature | no | core | Apache-2.0 (OpenCV >= 4.5 and opencv_contrib) |
| ORB | local_feature | yes | core | Apache-2.0 (OpenCV >= 4.5 and opencv_contrib) |
| ORB2 | local_feature | yes | core | GPL-3.0 (ORBextractor from raulmur/ORB_SLAM2) |
| R2D2 | local_feature | yes | core | CC BY-NC-SA 3.0, non-commercial (naver/r2d2) |
| RDD | local_feature | yes | core | Apache-2.0 (code); weights distributed by the authors with the repository |
| ROOT_SIFT | local_feature | yes | core | pyslam wrapper GPL-3.0 on OpenCV SIFT (Apache-2.0) |
| SHI_TOMASI | local_feature | no | core | pyslam wrapper GPL-3.0 on OpenCV (Apache-2.0) |
| SIFT | local_feature | yes | core | Apache-2.0 (OpenCV >= 4.5 and opencv_contrib) |
| SOSNET | local_feature | yes | core | no license in the upstream repository (yuruntian/SOSNet): all rights reserved |
| STAR | local_feature | no | core | Apache-2.0 (OpenCV >= 4.5 and opencv_contrib) |
| SUPERPOINT | local_feature | yes | core | Magic Leap academic license: non-commercial research use only (MagicLeapResearch/SuperPointPretrainedNetwork) |
| SURF | local_feature | yes | core | Apache-2.0 (opencv_contrib); patented algorithm in the nonfree module (OPENCV_ENABLE_NONFREE) |
| TFEAT | local_feature | yes | core | MIT (vbalnt/tfeat) |
| VGG | local_feature | yes | core | Apache-2.0 (OpenCV >= 4.5 and opencv_contrib) |
| XFEAT | local_feature | yes | core | code and weights Apache-2.0 (verlab/accelerated_features) |
| BF | pair_matcher | no | core | Apache-2.0 (OpenCV >= 4.5 and opencv_contrib) |
| FLANN | pair_matcher | no | core | Apache-2.0 (OpenCV >= 4.5 and opencv_contrib) |
| XFEAT | pair_matcher | no | core | code and weights Apache-2.0 (verlab/accelerated_features) |
| LIGHTGLUE | pair_matcher | no | core | code and weights Apache-2.0 (cvg/LightGlue); the paired local feature keeps its own license |
| LOFTR | pair_matcher | no | dense_matchers | code Apache-2.0 (kornia); LoFTR weights Apache-2.0 (zju3dv/LoFTR) |
| MAST3R | pair_matcher | no | dense_matchers | CC BY-NC-SA 4.0, non-commercial (naver/mast3r) |
| ROMA | pair_matcher | no | dense_matchers | code and weights MIT; DINOv2 Apache-2.0; tiny-RoMa uses pyslam's vendored XFeat (Apache-2.0) |
| TINY_ROMA | pair_matcher | no | dense_matchers | code and weights MIT; DINOv2 Apache-2.0; tiny-RoMa uses pyslam's vendored XFeat (Apache-2.0) |
| FLEXGLUE | pair_matcher | no | core | code MIT (cvg/FlexGlue); weights flexglue.pth: matcher and descriptor heads MIT, DINOv3 ConvNeXt-B backbone under the DINOv3 License (redistribution only with the license, publications must acknowledge DINOv3, no ITAR/military end uses); the paired local feature keeps its own license |
| MEGALOC | global_descriptor | no | vpr | MIT (gmberton/MegaLoc) |
| COSPLACE | global_descriptor | no | vpr | wrapper GPL-3.0 (VPR_Tutorial); CosPlace code and weights MIT (gmberton/CosPlace) |
| EIGENPLACES | global_descriptor | no | vpr | wrapper GPL-3.0 (VPR_Tutorial); EigenPlaces code and weights MIT (gmberton/EigenPlaces) |
| NETVLAD | global_descriptor | no | vpr | MIT (QVPR/Patch-NetVLAD) |
| ALEXNET | global_descriptor | no | vpr | wrapper GPL-3.0 (VPR_Tutorial); AlexNet BSD-3-Clause (torchvision) |
| SAD | global_descriptor | no | vpr | GPL-3.0 (VPR_Tutorial); no weights |
| HDC-DELF | global_descriptor | no | vpr | wrapper GPL-3.0 (VPR_Tutorial); DELF weights Apache-2.0 (TF Hub google/delf) |
| SALAD | global_descriptor | no | vpr | code and weights GPL-3.0 (same as pyslam); DINOv2 backbone Apache-2.0 |
| BOQ | global_descriptor | no | vpr | MIT; DINOv2 backbone Apache-2.0 |
<!-- END GENERATED VISUAL MODEL TABLE -->

Generated from the registry with `python -m pyslam.visual_models table`.

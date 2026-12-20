<p align="center"><img src="./images/pyslam-logo.png" height="160"></p>

# pySLAM v2.16.2

Author: **[Luigi Freda](https://www.luigifreda.com)**

 
**pySLAM** is a hybrid **python/C++** implementation of a *Visual SLAM* pipeline (Simultaneous Localization And Mapping) that supports **monocular**, **stereo** and **RGBD** cameras. It provides the following features in a **single python environment**:
- A wide range of classical and modern **[local features](#supported-local-features)** and **[matchers](#supported-matchers)** with a convenient interface for their integration, including learned features and matchers such as *DeDoDe v2*, *RDD*, *FlexGlue*, *RoMa* and *tiny-RoMa*. All visual models are described by a common [model catalog](./docs/visual_features.md), with a one-command installer (`./scripts/install_visual_model.sh`).
- Multiple loop closing methods, including **[descriptor aggregators](#supported-global-descriptors-and-local-descriptor-aggregation-methods)** such as visual Bag of Words (*BoW*, *iBow*), Vector of Locally Aggregated Descriptors (*VLAD*) and modern **[global descriptors](#supported-global-descriptors-and-local-descriptor-aggregation-methods)** (image-wise descriptors such as *SAD*, *NetVLAD*, *HDC-Delf*, *CosPlace*, *EigenPlaces*, *Megaloc*, *SALAD*, *BoQ*).
- A **[volumetric reconstruction pipeline](#volumetric-reconstruction)** that processes depth and color images using volumetric integration to produce dense reconstructions. It supports different voxel grid models (with semantic support) and **TSDF** with voxel hashing, and incremental **Gaussian Splatting**. 
- Integration of **[depth prediction models](#depth-prediction)** within the SLAM pipeline. These include *DepthPro*, *DepthAnythingV2*, *DepthAnythingV3*, *RAFT-Stereo*, *CREStereo*, etc.  
- A suite of segmentation models for **[semantic understanding](#semantic-mapping-and-image-segmentation)** of the scene, such as *DeepLabv3*, *Segformer*, *CLIP*, *DETIC*, *EOV-SEG*, *ODISE*, *RFDETR*, *YOLO*, etc.
- Additional tools for VO (Visual Odometry) and SLAM, with built-in support for both **g2o** and **GTSAM**, along with custom Python bindings for features not available in the original libraries.
- A modular **sparse-SLAM core**, implemented in **both Python and C++** (with custom pybind11 bindings), allowing users to switch between _high-performance/speed_ and _high-flexibility_ modes. The Python and C++ implementations are interoperable: maps saved by one can be loaded by the other. Further details [here](cpp/core/slam/README.md).
- A C++ **[direct and semi-direct SLAM](docs/direct_slam.md)** pipeline (`main_slam_direct.py`) with three tracking modes: *KLT* tracks, *hybrid* sparse photometric alignment, and an *SVO*-style **semi-direct** mode with a Bayesian inverse-depth filter. It supports **stereo** and **RGBD** input, plus **monocular** in semi-direct mode, with local bundle adjustment and the same loop closing as the sparse pipeline (with a Sim(3) correction for monocular). Further details [here](docs/direct_slam.md).
- A modular pipeline for **feed-forward inference of 3D scenes from multiple images**. Supports models like *DUSt3R*, *Mast3r*, *MV-DUSt3R*, *VGGT*, *Robust VGGT*, *DepthFromAnythingV3*, *Fast3R*, *SOLV3R*, and *LoopMap*, with incremental and streaming sessions for views added over time. Further details [here](pyslam/scene_from_views/README.md).
- Built-in support for over **[10 dataset types](#datasets)**.
  
pySLAM serves as a flexible baseline framework to experiment with VO/SLAM techniques, *[local features](#supported-local-features)*, *[descriptor aggregators](#supported-global-descriptors-and-local-descriptor-aggregation-methods)*, *[global descriptors](#supported-global-descriptors-and-local-descriptor-aggregation-methods)*, *[volumetric integration](#volumetric-reconstruction)*, *[depth prediction](#depth-prediction)*, *[semantic mapping](#semantic-mapping-and-image-segmentation)* and *[direct and semi-direct tracking](docs/direct_slam.md)*. It allows to explore, prototype and develop VO/SLAM pipelines both in Python and C++. pySLAM is a research framework and a work in progress.

**Enjoy it!**

<p align="center">
  <img src="./images/pyslam.gif" alt="pySLAM - Stereo mapping example" height="320">
</p>

<p align="center">
  <img src="./images/depth-prediction.png" alt="pySLAM - Depth prediction" height="160">
  <img src="./images/dense-reconstruction-with-depth-prediction.png" alt="pySLAM - Depth prediction and 3D Reconstruction" height="160">
</p>

<p align="center">
  <img src="./images/semantic_mapping.png" alt="pySLAM - Semantic Mapping" height="160">
</p>

<p align="center">
  <img src="./images/dense-reconstruction-composition.gif"
       alt="pySLAM - Dense reconstruction - Gaussian Splatting"
       height="320">
</p>

See the demo **video** for release v2.10.0
<p align="center">
  <a href="https://www.youtube.com/watch?v=jzwKByzyqzg" target="_blank" rel="noopener noreferrer">
    <img src="https://img.youtube.com/vi/jzwKByzyqzg/0.jpg"
         alt="▶ Video: pySLAM demo v2.10.0"
         height="300"/>
  </a>
</p>

## Table of contents

<!-- TOC -->

- [pySLAM v2.16.2](#pyslam-v2162)
  - [Table of contents](#table-of-contents)
  - [Overview](#overview)
    - [Main Scripts](#main-scripts)
    - [System overview](#system-overview)
  - [Install](#install)
    - [Main requirements](#main-requirements)
    - [Ubuntu](#ubuntu)
    - [macOS](#macos)
    - [Docker](#docker)
    - [How to install non-free OpenCV modules](#how-to-install-non-free-opencv-modules)
    - [Troubleshooting and performance issues](#troubleshooting-and-performance-issues)
  - [Usage](#usage)
    - [Visual odometry](#visual-odometry)
    - [Full SLAM](#full-slam)
    - [Direct and semi-direct SLAM](#direct-and-semi-direct-slam)
    - [Selecting a dataset and different configuration parameters](#selecting-a-dataset-and-different-configuration-parameters)
    - [Feature extraction and matching](#feature-extraction-and-matching)
    - [Loop closing and relocalization](#loop-closing-and-relocalization)
      - [Vocabulary management](#vocabulary-management)
      - [Vocabulary-free loop closing](#vocabulary-free-loop-closing)
      - [Verify your loop detection configuration and verify vocabulary compatibility](#verify-your-loop-detection-configuration-and-verify-vocabulary-compatibility)
        - [Loop detection method based on a pre-trained vocabulary](#loop-detection-method-based-on-a-pre-trained-vocabulary)
        - [Missing vocabulary for the selected front-end descriptor type](#missing-vocabulary-for-the-selected-front-end-descriptor-type)
    - [Volumetric reconstruction](#volumetric-reconstruction)
      - [Dense reconstruction while running SLAM](#dense-reconstruction-while-running-slam)
      - [Reload a saved sparse map and perform dense reconstruction](#reload-a-saved-sparse-map-and-perform-dense-reconstruction)
      - [Reload and check your dense reconstruction](#reload-and-check-your-dense-reconstruction)
      - [Controlling the spatial distribution of keyframe FOV centers](#controlling-the-spatial-distribution-of-keyframe-fov-centers)
    - [Depth prediction](#depth-prediction)
      - [Depth Pro 2](#depth-pro-2)
    - [Semantic mapping and Image Segmentation](#semantic-mapping-and-image-segmentation)
      - [Image Segmentation](#image-segmentation)
      - [Sparse Semantic Mapping](#sparse-semantic-mapping)
      - [Volumetric Semantic mapping](#volumetric-semantic-mapping)
    - [C++ Core Module](#c-core-module)
    - [Saving and reloading](#saving-and-reloading)
      - [Save a map](#save-a-map)
      - [Reload a saved map and relocalize in it](#reload-a-saved-map-and-relocalize-in-it)
      - [Trajectory saving](#trajectory-saving)
    - [Graph optimization engines](#graph-optimization-engines)
    - [SLAM GUI](#slam-gui)
    - [Unified log monitoring (tracking, mapping, loop closing, volumetric)](#unified-log-monitoring-tracking-mapping-loop-closing-volumetric)
    - [Evaluating SLAM](#evaluating-slam)
      - [Run a SLAM evaluation](#run-a-slam-evaluation)
      - [pySLAM performances and comparative evaluations](#pyslam-performances-and-comparative-evaluations)
    - [Feed-forward inference of 3D scenes from multiple image views](#feed-forward-inference-of-3d-scenes-from-multiple-image-views)
      - [Evaluating scene-from-views models](#evaluating-scene-from-views-models)
    - [Benchmarking and regression checks](#benchmarking-and-regression-checks)
  - [Supported components and models](#supported-components-and-models)
    - [Supported local features](#supported-local-features)
    - [Supported matchers](#supported-matchers)
    - [Supported global descriptors and local descriptor aggregation methods](#supported-global-descriptors-and-local-descriptor-aggregation-methods)
        - [Local descriptor aggregation methods](#local-descriptor-aggregation-methods)
        - [Global descriptors](#global-descriptors)
    - [Supported depth prediction models](#supported-depth-prediction-models)
    - [Supported volumetric mapping methods](#supported-volumetric-mapping-methods)
    - [Supported semantic segmentation methods](#supported-semantic-segmentation-methods)
    - [Supported models for feed-forward inference of 3D scenes from multiple images](#supported-models-for-feed-forward-inference-of-3d-scenes-from-multiple-images)
  - [Configuration](#configuration)
    - [Main configuration file](#main-configuration-file)
    - [Datasets](#datasets)
      - [KITTI Datasets](#kitti-datasets)
      - [TUM Datasets](#tum-datasets)
      - [TUM-VI Datasets](#tum-vi-datasets)
      - [ICL-NUIM Datasets](#icl-nuim-datasets)
      - [EuRoC Datasets](#euroc-datasets)
      - [Replica Datasets](#replica-datasets)
      - [Tartanair Datasets](#tartanair-datasets)
      - [7 Scenes dataset](#7-scenes-dataset)
      - [Neural RGBD dataset](#neural-rgbd-dataset)
      - [Rover dataset](#rover-dataset)
      - [ScanNet Datasets](#scannet-datasets)
      - [CLIO Datasets](#clio-datasets)
      - [ROS1 bags](#ros1-bags)
      - [ROS2 bags](#ros2-bags)
      - [MCAP files](#mcap-files)
      - [Video and Folder Datasets](#video-and-folder-datasets)
    - [Camera Settings](#camera-settings)
  - [References](#references)
  - [Credits](#credits)
  - [License](#license)
  - [Contributing to pySLAM](#contributing-to-pyslam)
  - [Roadmap](#roadmap)

<!-- /TOC -->

## Overview
 
```bash
├── benchmarking         # Visual-model and SLAM benchmark tools (not part of pytest)
├── cpp
│   ├── modules          # utility extensions: hamming, glutils, solvers, volumetric, camera_models, ...
│   ├── casters          # shared pybind11 type casters (OpenCV, nlohmann json, Dict/List)
│   ├── core
│   │   ├── camera       # C++ camera models, projection math, rig geometry, camera g2o/gtsam edges
│   │   ├── common       # shared C++ headers (Eigen aliases, smart pointers, serialization, drawing)
│   │   ├── slam         # sparse-SLAM C++ core, exposed as the cpp_core module
│   │   │   └── direct   # direct SLAM frontend (klt/hybrid/semi_direct) and local BA, also in cpp_core
│   │   └── semantics    # semantic-mapping sources compiled into cpp_core
│   └── lib              # built Python extension modules
├── data                 # Sample input/output data
├── docs                 # Documentation files
├── pyslam               # Core Python package
│   ├── dense
│   ├── depth_estimation
│   ├── evaluation
│   ├── io
│   ├── local_features
│   ├── loop_closing
│   ├── scene_from_views # Unified 3D scene reconstruction from multiple views
│   ├── semantics
│   ├── slam
│   │   └── cpp          # Python facade that imports cpp_core
│   ├── utilities
│   ├── visual_models    # Model catalog, weight resolver and installer
│   ├── viz
├── scripts              # Shell utility scripts
├── settings             # Dataset/configuration files
├── examples             # Usage examples
├── tests                # Automated tests
├── thirdparty           # External dependencies
```

### Main Scripts

* `main_vo.py` combines the simplest VO ingredients without performing any image point triangulation or windowed bundle adjustment. At each step $k$, `main_vo.py` estimates the current camera pose $C_k$ relative to the previous one $C_{k-1}$. The inter-frame pose estimation returns $[R_{k-1,k},t_{k-1,k}]$ with $\Vert t_{k-1,k} \Vert=1$. With this basic, "educational" approach, you need to use a ground truth in order to recover a correct inter-frame scale $s$ and estimate a valid trajectory by composing $C_k = C_{k-1} [R_{k-1,k}, s t_{k-1,k}]$. This script is a first start to understand the basics of inter-frame feature tracking and camera pose estimation.

* `main_slam.py` adds feature tracking along multiple frames, point triangulation, keyframe management, bundle adjustment, loop closing, dense mapping and depth inference in order to estimate the camera trajectory and build both a sparse and dense map. It's a full SLAM pipeline and includes all the basic and advanced blocks which are necessary to develop a real visual SLAM pipeline.

* `main_slam_direct.py` runs the C++ direct-SLAM pipeline, whose tracking needs no descriptors. It has three modes: `klt` tracks grid FAST or GFTT corners with pyramidal Lucas-Kanade and estimates the pose from reprojection error, `hybrid` adds sparse photometric refinement to `klt`, and `semi_direct` is SVO-style patch alignment with inverse-depth seeds. Local bundle adjustment refines the shared landmarks and keyframe poses. `klt` and `hybrid` need stereo or RGBD input; `semi_direct` also runs on monocular input. Raw-pixel camera models (Kannala-Brandt, rational pinhole, double sphere; e.g. native TUM-VI) are tracked directly on the distorted images. For a distorted pinhole with monocular or RGBD input, the runner by default remaps each image to an undistorted pinhole with the same intrinsics (depth with nearest neighbor); `--distortion model` instead tracks the raw images with the equivalent rational model. Stereo pinhole input must be rectified. When `Parameters.kUseLoopClosing` is enabled, the standard `LoopClosing` thread runs on separately extracted descriptor keyframes, writes corrected poses back into the direct map (a Sim(3) correction for monocular), and relocalizes after a tracking loss, as in `main_slam.py`; `--no-loop-closing` disables it. The standard 3D viewer and feature-trail drawing are reused; dense and semantic mapping are not included. See the [direct-SLAM guide](./docs/direct_slam.md) for modes, parameters, architecture diagrams, and trajectory export.

* `main_feature_matching.py` shows how to use the basic feature tracker capabilities (*feature detector* + *feature descriptor* + *feature matcher*) and allows to test the different available local features. 

* `main_depth_prediction.py` shows how to use the available depth inference models to get depth estimations from input color images.
  
* `main_map_viewer.py` reloads a saved map and visualizes it. Further details on how to save a map [here](#reload-a-saved-map-and-relocalize-in-it).

* `main_map_dense_reconstruction.py` reloads a saved map and uses a configured volumetric integrator to obtain a dense reconstruction (see [here](#volumetric-reconstruction)). 

* `main_semantic_image_segmentation.py` infers and visualize extracted semantic information on each frame of the selected dataset.

* `main_scene_from_views.py` infers 3D scenes from multiple images using models like DUSt3R, Mast3r, MV-DUSt3R, VGGT, Robust VGGT, DepthFromAnythingV3, Fast3R, SOLV3R, and LoopMap (see [here](#feed-forward-inference-of-3d-scenes-from-multiple-image-views)).  


**Evaluation**:
* `main_evaluation_slam.py` enables automated SLAM evaluation by executing `main_slam.py` across a collection of datasets and configuration presets (see [here](#evaluating-slam)).

* `main_evaluation_scene_from_views.py` evaluates the scene-from-views models on datasets with ground truth: camera poses and 3D reconstruction accuracy (see [here](#evaluating-scene-from-views-models)).

* The `benchmarking` folder has performance and regression tools for development, not accuracy reports (see [here](#benchmarking-and-regression-checks)).

Other usage scripts are in the `examples` folder. Automated checks are in `tests`; see [tests/README.md](./tests/README.md).

### System overview      

[This page](./docs/system_overview.md) provides a high-level system overview, including diagrams that illustrate the main **workflow**, key **components**, and **class** relationships and dependencies.

**paper**: ["pySLAM: An Open-Source, Modular, and Extensible Framework for SLAM"](https://arxiv.org/abs/2502.11955), *Luigi Freda*      
You may find an updated version of the paper [here](./docs/tex/document.pdf).

**presentation**: [_"pySLAM and slamplay: Modular, Extensible SLAM Tools for Rapid Prototyping and Integration"_](https://docs.google.com/presentation/d/e/2PACX-1vSHoOR5-oiL7yDkowOe3mCbPvq4-qZzmWWZFswvCEiSMLkyUQoXgoODiG4GZL8pMpKTqqJUZ3auk0T-/pub?start=false&loop=false&delayms=3000), *Luigi Freda*    
RSS 2025 Workshop: _Unifying Visual SLAM_. The recorded talk is available [here](https://www.youtube.com/watch?v=OsS4XzVDSj4).

--- 
## Install 

First, clone this repo and its submodules by running 
```bash
git clone --recursive https://github.com/luigifreda/pyslam.git
cd pyslam 
```

Then, from the repo root, under **Ubuntu** and **macOS** you can simply run:
```bash
# pixi shell      # If you want to use pixi (experimental), run this commented command as a first step to prepare the installation. 
./install_all.sh   # Unified install procedure 
```

Grab a coffee. It will take a while.

<!-- After the install process, you can build the **C++ core**:
```
. pyenv-activate.sh
./build_cpp_core.sh 
``` -->

The install scripts create a **single Python environment** `pyslam` that hosts all the [supported components and models](#supported-components-and-models). If `conda` is available, it automatically uses it; otherwise, it installs and uses `venv`. An internet connection is required.

The models integrated through pinned sources (*DeDoDe v2*, *RDD*, *FlexGlue*, *RoMa*, *tiny-RoMa*, *SALAD*, *BoQ*, *MegaLoc* and the *LoFTR* weights) can be prefetched with `./scripts/install_visual_model.sh`, which also verifies their checksums. They are also downloaded on first use. See [installing models](./docs/visual_features.md#installing-models).

Refer to these links for further details about the specific install procedures that are supported.
- **Ubuntu**  [=>](#ubuntu)
- **macOS** [=>](#macos)  
- **Windows+WSL2** [=>](https://github.com/luigifreda/pyslam/issues/51)
- **Docker** [=>](#docker)

Once you completed the install procedure you can jump the [usage section](#usage).

### Main requirements

* Python **3.12.11**
* OpenCV >=4.10 (see [below](#how-to-install-non-free-opencv-modules))
* PyTorch >=2.3.1
* Tensorflow >=2.13.1
* Kornia >=0.7.3
* Rerun
* You need **CUDA** in order to run Gaussian splatting and dust3r-based methods. Check you have installed a suitable version of **CUDA toolkit** by running `./cuda_config.sh` 

The internal pySLAM libraries are imported by using a `Config` instance (from [pyslam/config.py](./pyslam/config.py)) in the main or test scripts. If you encounter any issues or performance problems, please refer to the [TROUBLESHOOTING](./docs/TROUBLESHOOTING.md) file for assistance.


### Ubuntu 

The install procedure was tested under *Ubuntu 20.04*, *22.04* and *24.04*. 

- With **venv** (**recommended**): Follow the instructions reported [here](./docs/PYTHON-VIRTUAL-ENVS.md).  
- With **conda**: Run the procedure described in this other [file](./docs/CONDA.md).
- With **pixi**: Run `pixi shell` in the root folder of the repo before launching `./install_all.sh` (see this [file](./docs/PIXI.md) for further details). Currently, pixi support is experimental and may encounter issues with building and linking.

The install process creates a new Python virtual environment `pyslam`.

### macOS

Follow the instructions in this [file](./docs/MAC.md). The reported procedure was tested under *Sequoia 15.1.1* and *Xcode 16.1*.


### Docker

If you prefer docker or you have an OS that is not supported yet, you can use [rosdocker](https://github.com/luigifreda/rosdocker): 
- With its custom `pyslam` / `pyslam_cuda` docker files (follow the instructions [here](https://github.com/luigifreda/rosdocker#pyslam)). 
- With one of the suggested docker images (*ubuntu\*_cuda* or *ubuntu\**), where you can clone, build and run pyslam. 


### How to install non-free OpenCV modules

The provided install scripts take care of installing a recent opencv version (>=**4.10**) with non-free modules enabled (see [scripts/install_opencv_python.sh](./scripts/install_opencv_python.sh)). To quickly verify your installed opencv version run:
```bash       
#pixi shell           # If you use pixi, this activates the pyslam environment. 
. pyenv-activate.sh   # Activate `pyslam` python environment. Only needed once in a new terminal. Not needed with pixi.
./scripts/opencv_check.py
```
<!-- Otherwise, run the following commands: 
```bash       
python3 -c "import cv2; print(cv2.__version__)" # check opencv version               
python3 -c "import cv2; detector = cv2.xfeatures2d.SURF_create()"  # check if you have non-free OpenCV module support (no errors imply success)
``` -->

### Troubleshooting and performance issues

If you run into issues or errors during the installation process or at run-time, please, check the [docs/TROUBLESHOOTING.md](./docs/TROUBLESHOOTING.md) file. Before submitting a new git issue please read [here](docs/TROUBLESHOOTING.md#submitting-a-git-issue).

--- 

## Usage 

Open a new terminal and start experimenting with the scripts. In each new terminal, you are supposed to start with this command:
```bash
#pixi shell           # If you use pixi, this activates the pyslam environment. 
. pyenv-activate.sh   # Activate `pyslam` python environment. Only needed once in a new terminal. Not needed with pixi.
```
If you are using `pixi` then just run `pixi shell` to activate the `pyslam` environment.
The file [config.yaml](./config.yaml) serves as a single entry point to configure the system and its global configuration parameters contained in [pyslam/config_parameters.py](./pyslam/config_parameters.py). 
- The **C++ sparse-SLAM core** is enabled by default (`USE_CPP_CORE = True` in `pyslam/config_parameters.py`). Set it to `False`, or launch with `PYSLAM_USE_CPP=false`, to use the Python core.
- Further information on how to configure pySLAM are provided [here](#selecting-a-dataset-and-different-configuration-parameters).

 

### Visual odometry

<p align="center">
  <img src="./images/main-vo-rerun.png" height="300"/>
</p>


The basic **Visual Odometry** (VO) can be run with the following commands:
```bash
#pixi shell           # If you use pixi, this activates the pyslam environment. 
. pyenv-activate.sh   # Activate `pyslam` python environment. Only needed once in a new terminal. Not needed with pixi.
./main_vo.py
```
By default, the script processes a [KITTI](http://www.cvlibs.net/datasets/kitti/eval_odometry.php) video (available in the folder `data/videos`) by using its corresponding camera calibration file (available in the folder `settings`), and its groundtruth (available in the same `data/videos` folder). If matplotlib windows are used, you can stop `main_vo.py` by clicking on one of them and pressing the key 'Q'. As explained above, this very *basic* script `main_vo.py` **strictly requires a ground truth**. 

With RGBD datasets, you can also test the **RGBD odometry** with the classes `VisualOdometryRgbd` or `VisualOdometryRgbdTensor` (ground truth is not required here). 

**Important**: Refer to the [related notes](./docs/TROUBLESHOOTING.md#limitations-of-main_vopy-on-general-datasets) on the limitations of the basic monocular visual odometry approach implemented in `main_vo.py`. 

 

### Full SLAM

<p align="center">
  <img src="./images/STEREO.png" alt="pySLAM - Stereo mapping example" height="160">
  <img src="./images/RGBD2.png" alt="pySLAM - RGB-D mapping example" height="160">
  <img src="./images/kitti-stereo.png" alt="pySLAM - KITTI stereo example" height="160">
</p>

Similarly, you can test the **full SLAM** by running `main_slam.py`:
```bash
#pixi shell           # If you use pixi, this activates the pyslam environment. 
. pyenv-activate.sh   # Activate `pyslam` python environment. Only needed once in a new terminal. Not needed with pixi.
./main_slam.py
```

This will process the same default [KITTI](http://www.cvlibs.net/datasets/kitti/eval_odometry.php) video (available in the folder `data/videos`) by using its corresponding camera calibration file (available in the folder `settings`). You can stop it by clicking on one of the open windows and pressing the key 'Q' or closing the 3D Pangolin GUI. 

`main_slam.py` is the **indirect** (feature-based) pipeline. It detects keypoints, computes descriptors, finds correspondences by descriptor matching, and optimizes poses and map points on reprojection error. It supports monocular, stereo and RGBD input, and its core runs in Python or C++. For descriptor-free tracking, see [Direct and semi-direct SLAM](#direct-and-semi-direct-slam).

### Direct and semi-direct SLAM

`main_slam_direct.py` differs from `main_slam.py` in how correspondences are found and, depending on the mode, in the error that the pose minimizes:

| Pipeline / mode           | Correspondences             | Pose estimation                                        | Input              |
| ------------------------- | --------------------------- | ------------------------------------------------------ | ------------------ |
| `main_slam.py` (indirect) | Descriptor matching         | Reprojection error                                     | Mono, stereo, RGBD |
| `klt`                     | Lucas-Kanade tracks         | Reprojection error                                     | Stereo, RGBD       |
| `hybrid`                  | Lucas-Kanade tracks         | Reprojection error, then sparse photometric refinement | Stereo, RGBD       |
| `semi_direct` (SVO-style) | Photometric patch alignment | Photometric alignment, then reprojection error         | Mono, stereo, RGBD |

"Direct" in the pipeline name means that tracking uses image intensities instead of descriptors. Under the usual taxonomy, which looks at the minimized error, `klt` is still indirect (a descriptor-free KLT front end, as in VINS-Mono). `hybrid` adds a direct refinement step, and `semi_direct` is semi-direct in the SVO sense. In every mode, local BA is geometric (there is no photometric BA). Descriptors are extracted only on separate keyframes for loop closing and relocalization. See the [guide](./docs/direct_slam.md#direct-slam-klt-hybrid-and-semi-direct-tracking) for details.

Select a stereo or RGBD dataset (or a monocular one with `semi_direct` mode) and matching camera settings in `config.yaml`, build `cpp_core` with `./build_cpp_core.sh`, then run. All three modes run on an undistorted pinhole or a raw-pixel model such as native TUM-VI. A distorted pinhole with monocular or RGBD input is remapped to an undistorted pinhole by default, or tracked on its raw images with `--distortion model`:

```bash
python main_slam_direct.py -c config.yaml
# Or run without viewers for a short check:
python main_slam_direct.py -c config.yaml --headless --max-frames 100
```

`DIRECT_SLAM.mode` selects `klt` (Lucas-Kanade tracks + reprojection-error pose), `hybrid` (`klt` plus sparse photometric refinement and fallback), or `semi_direct` (planar-patch alignment, per-feature alignment, and inverse-depth seeds estimated with the SVO depth filter). `--mode` overrides it for a run. `direct` remains an alias of `hybrid`. Monocular input is accepted only for `semi_direct`. Camera settings can select that with `DIRECT_SLAM.monocular.mode` without changing the stereo mode, and `--mode` overrides both. Monocular loop closing applies a Sim(3) correction. Local BA is enabled by default and `--no-local-ba` disables automatic solves. Loop closing follows `Parameters.kUseLoopClosing` (enabled by default) and `--no-loop-closing` skips it. Details and configuration comments are in the [direct-SLAM guide](./docs/direct_slam.md) and [C++ component README](./cpp/core/slam/direct/README.md).

--- 

### Selecting a dataset and different configuration parameters

The file [config.yaml](./config.yaml) serves as a single entry point to configure the system, the target dataset and its global configuration parameters set in [pyslam/config_parameters.py](./pyslam/config_parameters.py). 

To process a different **dataset** with both VO and SLAM scripts, you need to update the file [config.yaml](./config.yaml):
* Select your dataset `type` in the section `DATASET` (further details in the section *[Datasets](#datasets)* below for further details). This identifies a corresponding dataset section (e.g. `KITTI_DATASET`, `TUM_DATASET`, etc). 
* Select the `sensor_type` (`mono`, `stereo`, `rgbd`) in the chosen dataset section.  
* Select the camera `settings` file in the dataset section (further details in the section *[Camera Settings](#camera-settings)* below).
* Set the `groundtruth_file` accordingly. Further details in the section *[Datasets](#datasets)* below (see also the files `pyslam/io/ground_truth.py`, `pyslam/io/convert_groundtruth_to_simple.py`).

You can use the section `GLOBAL_PARAMETERS` of the file [config.yaml](./config.yaml) to override the global configuration parameters set in [pyslam/config_parameters.py](./pyslam/config_parameters.py). This is particularly useful when running a [SLAM evaluation](#evaluating-slam).

---

### Feature extraction and matching

<p align="center">
  <img src="./images/feature-matching.png" height="200"/> <img src="./images/main-feature-matching.png" height="200"/>
</p>

If you just want to test the basic feature extraction and matching capabilities (*feature detector* + *feature descriptor* + *feature matcher*) and get a taste of the different available local features, run
```bash
#pixi shell           # If you use pixi, this activates the pyslam environment. 
. pyenv-activate.sh   # Activate `pyslam` python environment. Only needed once in a new terminal. Not needed with pixi.
./main_feature_matching.py
```

In any SLAM and VO, you can choose any detector/descriptor among *ORB*, *SIFT*, *SURF*, *BRISK*, *AKAZE*, *SuperPoint*, etc. (see the section *[Supported Local Features](#supported-local-features)* below for further information). 

Some basic examples are available in the subfolder `examples/cv`. In particular, as for feature detection/description, you may want to take a look at [examples/cv/example_feature_manager.py](./examples/cv/example_feature_manager.py) too.

---

### Loop closing and relocalization


<p align="center">
  <img src="./images/loop-detection2.png" height="300" /> 
</p>

Many [loop closing methods](#loop-closing-and-relocalization) are available, combining different [aggregation methods](#local-descriptor-aggregation-methods) and [global descriptors](#global-descriptors).

While running full SLAM, loop closing is enabled by default and can be disabled by setting `kUseLoopClosing=False` in `pyslam/config_parameters.py`. Different configuration options `LoopDetectorConfigs` can be found in [pyslam/loop_closing/loop_detector_configs.py](./pyslam/loop_closing/loop_detector_configs.py): Code comments provide additional useful details.

One can start experimenting with loop closing methods by using the examples in `examples/loopclosing`. The example [examples/loopclosing/example_loop_detector.py](./examples/loopclosing/example_loop_detector.py) is the recommended entry point.


#### Vocabulary management 

`DBoW2`, `DBoW3`, and `VLAD` require **pre-trained vocabularies**. ORB-based vocabularies are automatically downloaded into the `data` folder (see [pyslam/loop_closing/loop_detector_configs.py](pyslam/loop_closing/loop_detector_configs.py)).

To create a new vocabulary, follow these steps:

1. **Generate an array of descriptors**: Use the script `examples/loopclosing/example_gen_des_array_from_imgs.py` to generate the array of descriptors that will be used to train the new vocabulary. Select your desired descriptor type via the tracker configuration. 

2.  **DBOW vocabulary generation**: Train your target DBOW vocabulary by using the script `examples/loopclosing/example_gen_dbow_voc_from_des_array.py`.

3. **VLAD vocabulary generation**: Train your target VLAD "vocabulary" by using the script `examples/loopclosing/example_gen_vlad_voc_from_des_array.py`.

Once you have trained the vocabulary, you can add it in [pyslam/loop_closing/loop_detector_vocabulary.py](./pyslam/loop_closing/loop_detector_vocabulary.py) and correspondingly create a new loop detector configuration in [pyslam/loop_closing/loop_detector_configs.py](./pyslam/loop_closing/loop_detector_configs.py) that uses it.

#### Vocabulary-free loop closing

Most methods do not require pre-trained vocabularies. Specifically:
- `iBoW` and `OBindex2`: These methods incrementally build bags of binary words and, if needed, convert (front-end) non-binary descriptors into binary ones. 
- Others: Methods like `HDC_DELF`, `SAD`, `AlexNet`, `NetVLAD`, `CosPlace`, `EigenPlaces`, `Megaloc`, `SALAD`, and `BoQ` directly extract their specific **global descriptors** and process them using dedicated aggregators, independently from the used front-end descriptors.

As mentioned above, only `DBoW2`, `DBoW3`, and `VLAD` require pre-trained vocabularies.

#### Verify your loop detection configuration and verify vocabulary compatibility

##### Loop detection method based on a pre-trained vocabulary

When selecting a **loop detection method based on a pre-trained vocabulary** (such as `DBoW2`, `DBoW3`, and `VLAD`), ensure the following:
1. The back-end and the front-end are using the same descriptor type (this is also automatically checked for consistency) or their descriptor managers are independent (see further details in the configuration options `LoopDetectorConfigs` available in [pyslam/loop_closing/loop_detector_configs.py](pyslam/loop_closing/loop_detector_configs.py)).
2. A corresponding pre-trained vocabulary is available. For more details, refer to the [vocabulary management section](#vocabulary-management).

##### Missing vocabulary for the selected front-end descriptor type

If you lack a compatible vocabulary for the selected front-end descriptor type, you can follow one of these options:     
1. Create and load the vocabulary (refer to the [vocabulary management section](#vocabulary-management)).     
2. Choose an `*_INDEPENDENT` loop detector method, which works with an independent local_feature_manager.     
3. Select a vocabulary-free loop closing method.      
   
See the file [pyslam/loop_closing/loop_detector_configs.py](./pyslam/loop_closing/loop_detector_configs.py) for further details.

---

### Volumetric reconstruction


<p align="center">
  <img src="./images/dense-reconstruction2.png" height="300" /> 
</p>

#### Dense reconstruction while running SLAM 

The SLAM back-end hosts a volumetric reconstruction pipeline. This is disabled by default. You can enable it by setting `kDoVolumetricIntegration=True` and selecting your preferred method `kVolumetricIntegrationType` in `pyslam/config_parameters.py`. At present, the following methods are available:
- `VOXEL_GRID`, `VOXEL_SEMANTIC_GRID`, `VOXEL_SEMANTIC_PROBABILISTIC_GRID`: Voxel grid implementations that leverage parallel spatial hashing, supporting both direct voxel hashing and indirect voxel-block hashing strategies. Parallel execution is managed using TBB, and the design accommodates both simple and semantic voxels. 
- `TSDF` (Truncated Signed Distance Function): It is able to return in output either a pointcloud or a mesh. 
- `GAUSSIAN_SPLATTING` (Incremental Gaussian splatting).
 
See [pyslam/dense/volumetric_integrator_types.py](pyslam/dense/volumetric_integrator_types.py). Note that you need CUDA in order to run `GAUSSIAN_SPLATTING` method. Further information about the volumetric grid models is available [here](./cpp/modules/volumetric/README.md).

At present, the volumetric reconstruction pipeline works with:
- RGBD datasets 
- When a [depth estimator](#depth-prediction) is used
  * in the back-end with STEREO datasets (you can't use depth prediction in the back-end with MONOCULAR datasets, further details [here](#depth-prediction))
  * in the front-end (to emulate an RGBD sensor) and a depth prediction/estimation gets available for each processed keyframe. 

To obtain a mesh as output, set `kVolumetricIntegrationTsdfExtractMesh=True` in `pyslam/config_parameters.py`.

#### Reload a saved sparse map and perform dense reconstruction 

Use the script `main_map_dense_reconstruction.py` to reload a saved sparse map and perform dense reconstruction by using its posed keyframes as input. You can select your preferred dense reconstruction method directly in the script. 

- To check what the volumetric integrator is doing, run in another shell `tail -f logs/volumetric_integrator.log` (from repository root folder).
- To save the obtained dense and sparse maps, press the `Save` button on the GUI. 

#### Reload and check your dense reconstruction 

You can check the output pointcloud/mesh by using [CloudCompare](https://www.cloudcompare.org/). 

In the case of a saved Gaussian splatting model, you can visualize it by:
1. Using the [superslat editor](https://playcanvas.com/supersplat/editor) (drag and drop the saved Gaussian splatting `.ply` pointcloud in the editor interface). 
2. Getting into the folder `examples/gaussian_splatting` and running:      
    `python example_gsm.py --load <gs_checkpoint_path>`      
    The directory ` <gs_checkpoint_path>` is expected to have the following structure:      
    ```bash
    ├── gs_checkpoint_path
        ├── pointcloud   # folder containing different subfolders, each one with a saved .ply encoding the Gaussian splatting model at a specific iteration/checkpoint
        ├── last_camera.json
        ├── config.yml
    ```

#### Controlling the spatial distribution of keyframe FOV centers

If you are targeting volumetric reconstruction while running SLAM, you can enable a **keyframe generation policy** designed to manage the spatial distribution of keyframe field-of-view (FOV) centers. The *FOV center of a camera* is defined as the backprojection of its image center, calculated using the median depth of the frame. With this policy, a new keyframe is generated only if its FOV center lies beyond a predefined distance from the nearest existing keyframe's FOV center. You can enable this policy by setting the following parameters in the yaml setting:
```yaml
KeyFrame.useFovCentersBasedGeneration: 1  # compute 3D fov centers of camera frames by using median depth and use their distances to control keyframe generation
KeyFrame.maxFovCentersDistance: 0.2       # max distance between fov centers in order to generate a keyframe
```
or by setting the following parameters in `config_parameters.py`: 
```python
kUseFovCentersBasedKfGeneration = False  # Use FOV centers based keyframe generation; not considered if KeyFrame.useFovCentersBasedGeneration is set in yaml
kMaxFovCentersDistanceForKfGeneration = 0.2  # [m] Maximum distance between FOV centers for keyframe generation; not considered if KeyFrame.maxFovCentersDistance is set in yaml
```

---

### Depth prediction

The available depth prediction models can be utilized both in the SLAM back-end and front-end. 
- **Back-end**: Depth prediction can be enabled in the [volumetric reconstruction](#volumetric-reconstruction) pipeline by setting the parameter `kVolumetricIntegrationUseDepthEstimator=True` and selecting your preferred `kVolumetricIntegrationDepthEstimatorType` in `pyslam/config_parameters.py`. 
- **Front-end**: Depth prediction can be enabled in the front-end by setting the parameter `kUseDepthEstimatorInFrontEnd` in `pyslam/config_parameters.py`. This feature estimates depth images from input color images to emulate a RGBD camera. Please, note this functionality is still *experimental* at present time [WIP].   

**Notes**: 
* In the case of a **monocular SLAM**, do NOT use depth prediction in the back-end volumetric integration: The SLAM (fake) scale will conflict with the absolute metric scale of depth predictions. With monocular datasets, you can enable depth prediction to run in the front-end (to emulate an RGBD sensor).
- Depth inference may be very slow (for instance, with DepthPro it takes ~1s per image on a typical machine). Therefore, the resulting volumetric reconstruction pipeline may be very slow. Depth Pro 2 is much faster (see below).

Refer to the file `pyslam/depth_estimation/depth_estimator_factory.py` for further details. Both stereo and monocular prediction approaches are supported. You can test depth prediction/estimation by using the script `main_depth_prediction.py`. The factory imports the wrapper of the selected estimator (and its thirdparty package) only when it is constructed, so a missing optional integration raises a `DepthEstimatorUnavailable` error only when you select it.

#### Depth Pro 2

`DEPTH_PRO_2` ([Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2)) predicts metric depth at the full input resolution. Its weights are downloaded on first use. They are licensed for non-commercial research only. Set these parameters in `pyslam/config_parameters.py`:
- `kDepthPro2ModelName`: `depthpro2-s` (24M params), `depthpro2-b` (97M, default), `depthpro2-l` (334M) or `depthpro2-h` (872M). The S model is fast but noticeably less accurate on single images.
- `kDepthPro2Streaming`: when `True`, each frame also attends the previous `kDepthPro2StreamingWindow - 1` frames, which gives temporally consistent depth. Enable it only when the estimator receives every frame in order, as in the front-end or in `main_depth_prediction.py`. Keep it off in the back-end volumetric integration, which only sees keyframes.

When a camera is given, its `fx` (scaled to the image width) is used as the focal length. Without one, the model estimates it per image, and the metric scale varies more from frame to frame. Sky and other infinitely far pixels get depth 0 (invalid). On a TUM fr3 sequence, `depthpro2-b` takes ~40 ms per 640x480 frame on a laptop RTX A3000 GPU (~65 ms with streaming; Depth Pro: ~1 s) and is slightly more accurate than Depth Pro. With streaming enabled, its frame-to-frame scale flicker drops about 3.5 times. You can try it with `examples/depth_estimation/example_depth_pro_2.py`.

---

### Semantic mapping and Image Segmentation

The sparse semantic mapping pipeline can be enabled by setting `kDoSparseSemanticMappingAndSegmentation=True` in `pyslam/config_parameters.py`. The default segmentation models assigned to each dataset are specified in `pyslam/semantics/semantic_mapping_configs.py`. You can override the currently used segmentation model by setting `kSemanticSegmentationType` in `config_parameters.py`. 

#### Image Segmentation

<p align="center">
  <img src="./images/semantic_image_segmentation.png" alt="3D Sparse Semantic Mapping" height="600"/>
</p>

Different segmentation methods are available (see [here](./docs/semantics.md) for further details). See the following **video** for a quick preview. 
<p align="center">
  <a href="https://www.youtube.com/watch?v=2pJ9iWtQiT8" target="_blank">
    <img src="https://img.youtube.com/vi/2pJ9iWtQiT8/maxresdefault.jpg"
         alt="▶ Video: Image segmentation demo"
         height="300"/>
  </a>
</p>


**Panoptic/Instance segmentation:**
  - `DETIC`: from https://github.com/facebookresearch/Detic
    - Object detection-based (CenterNet2 + CLIP), supports large vocabularies (LVIS/COCO/OpenImages/Objects365).
    - Architecture: Object detector (CenterNet2) detects individual objects first, then segments each detection.
    - Can output both *"instances"* (direct instance segmentation) and *"panoptic_seg"* formats.
    - Instance extraction: Direct from object detections - each detected object = one instance ID.
    - Result: Robust instance segmentation - each detected object gets a unique instance ID, even for multiple objects of the same category (e.g., two pillows = two separate instances).
  - `ODISE`: from https://github.com/NVlabs/ODISE
    - Diffusion-based panoptic segmentation, leverages diffusion models for segmentation.
    - Architecture: Panoptic segmentation model that segments image into regions first, then classifies regions.
    - Only outputs *"panoptic_seg"* format - instances extracted from panoptic segments via *"isthing"* flag.
    - Instance extraction: Derived from panoptic segments - one segment may contain multiple objects if model groups them together (e.g., spatially connected objects of same category).
    - Result: Instance segmentation may merge multiple objects of the same category into a single instance (e.g., two pillows may be detected as one "pillow" instance).
  - `EOV_SEG`: from https://github.com/nhw649/EOV-Seg
    - Dual-backbone (CNN + ViT) with CLIP, text-prompt driven open vocabulary.
    - Architecture: Panoptic segmentation model (similar to ODISE) - segments image into regions first.
    - Only outputs *"panoptic_seg"* format - instances extracted from panoptic segments via *"isthing"* flag.
    - Instance extraction: Same as `ODISE` - derived from panoptic segments, may group multiple objects.
    - Result: Similar to `ODISE`, instance segmentation may group multiple objects of the same category together (e.g., two pillows may be detected as one "pillow" instance).

**Semantic segmentation:**
  - `DEEPLABV3`: from `torchvision`, pre-trained on COCO/VOC.
    - Semantic segmentation model from torchvision DeepLab's v3.
  - `SEGFORMER`: from `transformers`, pre-trained on Cityscapes or ADE20k.
    - Semantic segmentation model from transformer's Segformer.
  - `CLIP`: from `f3rm` package for open-vocabulary support.
    - Uses CLIP patch embeddings + text similarity to produce labels/probabilities (it is not a dedicated "segmentation head"). 

**Instance segmentation:**
  - `RFDETR`: from https://github.com/roboflow/rf-detr.git
    - RF-DETR instance segmentation; pretrained weights target COCO classes by default.
  - `YOLO`: from https://github.com/ultralytics/ultralytics/ 

#### Sparse Semantic Mapping

<p align="center">
  <img src="./images/3d_sparse_semantic_mapping.jpeg" alt="3D Sparse Semantic Mapping" height="300"/>
</p>


**Semantic features** are assigned to **keypoints** on the image and fused into map points. The semantic features can be:
- *Labels*: categorical labels as numbers.
- *Probability vectors*: probability vectors for each class.
- *Feature vectors*: feature vectors obtained from an encoder. This is generally used for open vocabulary mapping.

The simplest way to test the available segmentation models is to run: `main_semantic_image_segmentation.py`. 

Further information about the **semantic module** is available [here](docs/semantics.md).


#### Volumetric Semantic mapping

<p align="center">
  <img src="./images/3d_dense_semantic_mapping.png" alt="3D Dense Semantic Mapping" height="600"/>
</p>

Semantic volumetric mapping fuses per-keyframe semantic predictions into a dense 3D voxel grid, enabling semantic-aware reconstruction and optional object-level segmentation. The semantic volumetric integrators live in `pyslam/dense`, and they consume semantic predictions produced by `pyslam/semantics`.

Two semantic fusion backends are supported:
- **Confidence-counter fusion** (`VOXEL_SEMANTIC_GRID`): Each voxel stores the most frequently observed semantic class together with a confidence counter (majority voting).
- **Probabilistic fusion** (`VOXEL_SEMANTIC_PROBABILISTIC_GRID`): Each voxel maintains a full class probability distribution, updated using Bayesian fusion in log-space. This backend is recommended for improved robustness against noisy predictions and intermittent misclassifications.

Volumetric semantic mapping can be enabled by setting:
```python
kDoSparseSemanticMappingAndSegmentation = True  # enable sparse mapping and segmentation
kDoVolumetricIntegration = True  # enable volumetric integration
kVolumetricIntegrationType = "VOXEL_SEMANTIC_PROBABILISTIC_GRID"  # or "VOXEL_SEMANTIC_GRID"
```

Configuration notes:
- If `kDoSparseSemanticMappingAndSegmentation=True` and `kVolumetricIntegrationType="VOXEL_GRID"`, the factory warns and automatically switches to `VOXEL_SEMANTIC_PROBABILISTIC_GRID` to ensure semantic integration.
- If `kDoSparseSemanticMappingAndSegmentation=True` with a non-semantic volumetric integrator (e.g., `TSDF`, `GAUSSIAN_SPLATTING`), you will get a warning and semantic integration will be skipped.

If `kVolumetricSemanticIntegrationUseInstanceIds=True`, the volumetric integrator uses 2D instance IDs (from panoptic/instance segmentation backends) to build **3D object segments**. Object IDs are assigned via voting across observations and filtered by `kVolumetricSemanticIntegrationMinVoteRatio` and `kVolumetricSemanticIntegrationMinVotes`. This enables:
- Consistent 3D object grouping across views.
- Per-object colorization of the volumetric map.
- Improved object identity stability over time.

In particular, use the following _GUI buttons_ to toggle:
- `Color Semantics`: class/label color maps on both the 3D sparse map and the volumetric map.
- `Objects`: per-object color map on the volumetric map (requires instance IDs).
- `Draw Object BBs`: bounding boxes for detected 3D object segments.

More information about the **volumetric integration models** and their software architecture is available [here](docs/volumetric_mapping.md), and the **semantic module** is described [here](docs/semantics.md).

Known **limitations** in volumetric semantic mapping:
- _Resolution limits_: A fixed voxel size may blur thin structures and small objects.
- _Pose drift sensitivity_: Accumulated pose errors can smear semantic labels over time.
- _Instance ID dependence_: Inconsistent or noisy 2D instance IDs may lead to fragmented or unstable 3D objects.
- _Class imbalance bias_: Frequently observed classes may dominate both voting-based and probabilistic fusion, especially when class priors are implicit or unbalanced in the predictions.
- _Temporal class inconsistency_: Inconsistent semantic predictions across keyframes (e.g., label flickering or competing classes with similar confidence) may result in fragmented or unstable voxel labeling, even in densely observed areas.
- _Occlusions and visibility gaps_: Poorly observed regions may remain unlabeled or receive too few votes, increasing the risk of misclassification.

---
### C++ Core Module

The system provides a modular sparse-SLAM core, implemented in both C++ and Python, allowing users to switch between high-performance/speed and high-flexibility modes. The same `cpp_core` module contains the C++-only [direct and semi-direct frontend](./docs/direct_slam.md) (`cpp/core/slam/direct`). That pipeline has no Python implementation. See [Direct and semi-direct SLAM](#direct-and-semi-direct-slam).

The C++ core reimplements the sparse SLAM originally implemented in Python, exposing core SLAM classes (frames, keyframes, map points, maps, cameras, optimizers, tracking, and local mapping) to Python via pybind11. The C++ implementation follows a streamlined design where all core data resides in C++, with Python serving as an interface layer. C++ classes mirror their Python counterparts, maintaining identical interfaces and data field names (see this [table](./cpp/core/slam/README.md#table-of-corresponding-files)). When feasible, the bindings support zero-copy data exchange (e.g., descriptors) and safe memory ownership across the Python/C++ boundary, leveraging automatic zero-copy sharing of NumPy array memory with C++.

- The C++ sparse-SLAM core is enabled by default (`USE_CPP_CORE = True` in `pyslam/config_parameters.py`). Set it to `False`, or launch with `PYSLAM_USE_CPP=false`, to run the Python core instead.
- To rebuild the C++ core module, run
  ```bash
  . pyenv-activate.sh 
  ./build_cpp_core.sh
  ```

While this may be self-evident, it is important to keep in mind that when `USE_CPP_CORE = True`:
- The Python implementation of the sparse SLAM core is effectively bypassed, and any modifications to it will have no effect at runtime.
- All functional changes to the sparse SLAM C++ codebase must be rebuilt using `./build_cpp_core.sh` (as explained above) in order to take effect.

The camera classes (`cpp/core/camera`) and the headers shared by the C++ components (`cpp/core/common`) live outside `cpp/core/slam` and are compiled into the same `cpp_core` module. See [here](./cpp/core/slam/README.md) for further details, and the [camera](./cpp/core/camera/README.md) and [common](./cpp/core/common/README.md) READMEs for those folders.

---

### Saving and reloading

#### Save a map

When you run the script `main_slam.py` (`main_map_dense_reconstruction.py`):
- You can save the current map state by pressing the button `Save` on the GUI. This saves the current map along with front-end and back-end configurations into the default folder `results/slam_state` (`results/slam_state_dense_reconstruction`). 
- To change the default saving path, open `config.yaml` and update target `folder_path` in the section: 
  ```bash
  SYSTEM_STATE:
    folder_path: results/slam_state   # default folder path (relative to repository root) where the system state is saved or reloaded
  ```

#### Reload a saved map and relocalize in it 

- A saved map can be loaded and visualized in the GUI by running: 
  ```bash
  . pyenv-activate.sh   #  Activate pyslam python virtual environment. This is only needed once in a new terminal.
  ./main_map_viewer.py  #  Use the --path options to change the input path
  ```
  
- To enable map reloading and relocalization when running `main_slam.py`, open `config.yaml` and set 
  ```bash
  SYSTEM_STATE:
    load_state: True                  # Flag to enable SLAM state reloading (map state + loop closing state)
    folder_path: results/slam_state   # Default folder path (relative to repository root) where the system state is saved or reloaded
  ```

A couple of important notes:
- Pressing the `Save` button saves the current map, front-end, and back-end configurations. Reloading a saved map replaces the current system configurations to ensure descriptor compatibility.  
- The Python and C++ implementations are interoperable: maps saved by one can be loaded by the other.


#### Trajectory saving

Estimated trajectories can be saved in three **formats**: *TUM* (The Open Mapping format), *KITTI* (KITTI Odometry format), and *EuRoC* (EuRoC MAV format). pySLAM saves two **types** of trajectory estimates:

- **Online**: In *online* trajectories, each pose estimate depends only on past poses. A pose estimate is saved at the end of each front-end iteration for the current frame.
- **Final**: In *final* trajectories, each pose estimate depends on both past and future poses. A pose estimate is refined multiple times by LBA windows that include it, as well as by PGO and GBA during loop closures.


To enable trajectory saving, open `config.yaml` and search for the `SAVE_TRAJECTORY`: set `save_trajectory: True`, select your `format_type` (`tum`, `kitti`, `euroc`), and the output filename. For instance for a `kitti` format output:   
```bash
SAVE_TRAJECTORY:
  save_trajectory: True
  format_type: kitti             # Supported formats: `tum`, `kitti`, `euroc`
  output_folder: results/metrics # Relative to pyslam root folder 
  basename: trajectory           # Basename of the trajectory saving output
```

---

### Graph optimization engines

Currently, pySLAM supports both `g2o` and `gtsam` for graph optimization, with `g2o` set as the default engine. You can enable `gtsam` by setting to `True` the following parameters in `pyslam/config_parameters.py`:
```python
  # Optimization engine 
  kOptimizationFrontEndUseGtsam = True    
  kOptimizationBundleAdjustUseGtsam = True 
  kOptimizationLoopClosingUseGtsam = True 
```

Additionally, the `gtsam_factors` package provides custom Python bindings for features not available in the original gtsam framework. See [here](./thirdparty/gtsam_factors/README.md) for further details.

---

### SLAM GUI 

Some quick information about the non-trivial GUI buttons of `main_slam.py`: 
- `Step`: Enter in the *Step by step mode*. Press the button `Step` a first time to pause. Then, press it again to make the pipeline process a single new frame.
- `Save`: Save the map into the file `map.json`. You can visualize it back by using the script `main_map_viewer.py` (as explained above). 
- `Reset`: Reset SLAM system. 
- `Draw Ground Truth`:  If a ground truth dataset (e.g., KITTI, TUM, EUROC, or REPLICA) is loaded, you can visualize it by pressing this button. The ground truth trajectory will be displayed in 3D and will be progressively aligned with the estimated trajectory, updating approximately every 10-30 frames. As more frames are processed, the alignment between the ground truth and estimated trajectory becomes more accurate. After about 20 frames, if the button is pressed, a window will appear showing the Cartesian alignment errors along the main axes (i.e., $e_x$, $e_y$, $e_z$) and the history of the total $RMSE$ between the ground truth and the aligned estimated trajectories.

When volumetric semantic mapping is enabled, use the following buttons to toggle:
- `Colors semantics`: class/label color maps on both the 3D sparse map and the volumetric map.
- `Objects`: per-object color map on the volumetric map (requires instance IDs).
- `Draw object BBs`: bounding boxes for detected 3D object segments.

---

### Unified log monitoring (tracking, mapping, loop closing, volumetric)

This table report the sparse SLAM submodules along with their generated logs (stored in the `logs` folder):

| Module                         | Log file                    |
| ------------------------------ | --------------------------- |
| `local_mapping.py`             | `local_mapping.log`         |
| `loop_closing.py`              | `loop_closing.log`          |
| `loop_detecting_process.py`    | `loop_detecting.log`        |
| `global_bundle_adjustment.py`  | `gba.log`                   |
| `volumetric_integrator_<X>.py` | `volumetric_integrator.log` |
| `relocalizer.py`               | `relocalization.log`        |
| `semantic_segmentation_<X>.py` | `semantic_segmentation.log` |
| `semantic_mapping_<X>.py`      | `semantic_mapping.log`      |

At runtime, for debugging purposes, you can individually monitor any of the log files by running the following command:    
`tail -f logs/<log file name>`     
Otherwise, to check all logs at the same time, run this `tmux`-based script:          
`./scripts/tmux_logs.sh`           
To launch slam and check all logs, run:     
`./scripts/tmux_slam.sh`      
Press `CTRL+A` and then `CTRL+Q` to exit from `tmux` environment.

--- 

### Evaluating SLAM

#### Run a SLAM evaluation 

The `main_evaluation_slam.py` script enables automated SLAM evaluation by executing `main_slam.py` across a collection of **datasets** and configuration **presets**. The main input to the script is an evaluation configuration file (e.g., `pyslam/evaluation/slam/configs/evaluation.json`) that specifies which datasets and presets to be used. For convenience, sample configurations for the datasets `TUM`, `EUROC` and `KITTI` datasets are already provided in the `pyslam/evaluation/slam/configs/` directory.

For each evaluation run, results are stored in a dedicated subfolder within the `results` directory, containing all the computed metrics. These metrics are then processed and compared. The final output is a report, available in `PDF`, `LaTeX`, and `HTML` formats, that includes comparison tables summarizing the *Absolute Trajectory Error* (ATE), the maximum deviation from the ground truth trajectory and other metrics. 

You can find some obtained evaluation results [here](./docs/evaluations/evaluations.md).

#### pySLAM performances and comparative evaluations 

For a comparative evaluation of the "**online**" trajectory estimated by pySLAM versus the "**final**" trajectory estimated by ORB-SLAM3, check out this nice [notebook](https://github.com/anathonic/Trajectory-Comparison-ORB-SLAM3-pySLAM/blob/main/trajectories_comparison.ipynb). For more details about "*online*" and "*final*" trajectories, refer to this [section](#trajectory-saving).

**Note**: Unlike ORB-SLAM3, which only saves the final pose estimates (recorded after the entire dataset has been processed), pySLAM saves both online and final pose estimates. For details on how to save trajectories in pySLAM, refer to this [section](#trajectory-saving).
When you click the `Draw Ground Truth` button in the GUI (see [here](#slam-gui)), you can visualize the *Absolute Trajectory Error* (ATE or *RMSE*) history and evaluate both online and final errors up to the current time.


---

### Feed-forward inference of 3D scenes from multiple image views

<p align="center">
  <img src="./images/scene_from_views.png" alt="3D Sparse Semantic Mapping" height="300"/>
</p>

The folder `pyslam/scene_from_views` implements the `scene_from_views` factory: a **unified interface for feed-forward 3D scene reconstruction from multiple views** with a shared `reconstruct()` pipeline (`preprocess_images()` → `infer()` → `postprocess_results()`), plus optional optimizer post-processing. The API is consistent across models while preserving model-specific optimizations. See the main script `main_scene_from_views.py`.

- Feed-forward multi-view reconstruction (poses + fused 3D geometry directly from images): `SceneFromViewsDust3r`, `SceneFromViewsMast3r`, `SceneFromViewsMvdust3r`, `SceneFromViewsVggt`, `SceneFromViewsVggtRobust`, `SceneFromViewsFast3r`, `SceneFromViewsSolv3r`, `SceneFromViewsLoopMap`.
- Monocular depth pipeline with optional pose/intrinsic outputs when supported by the model variant: `SceneFromViewsDepthAnythingV3`.
- Global alignment stage for merging views (defaults): `SceneFromViewsDust3r` uses dense alignment; `SceneFromViewsMast3r` uses sparse alignment (both are configurable).
- Robust view filtering / outlier rejection: `SceneFromViewsVggtRobust` uses anchor-based attention + cosine scoring to reject low-confidence views, then re-runs inference on the survivors.
- Large-scale reconstruction (designed for 1000+ images in one forward pass): `SceneFromViewsFast3r`.
- Views added over time: `create_session("incremental" | "streaming")` returns a session that keeps one reconstruction up to date as views arrive, in the gauge of its first estimate, with stable view ids. `SceneFromViewsSolv3r` extends its solve natively (incremental: new views join the solve; streaming: bounded window, every frame answered on arrival); every other model gets a generic session that re-runs `reconstruct()` on the buffered views or on a sliding window and aligns each run with a similarity transform.

Note that `DUSt3R` and `MASt3R` are pairwise models: they take two images at a time. They are feed-forward per pair; multi-view reconstruction is then obtained by global alignment/optimization over all pairwise pointmaps. `MV-DUSt3R`, `VGGT`, and `Fast3R` are multi-view models that process all images simultaneously in a single forward pass. `SOLV3R` is a multi-view solver: a looped Transformer block refines one state per view over a number of calls, so a solve can be continued or extended with new views.

All models return a standardized `SceneFromViewsResult` with consistent field names; optional outputs (meshes, intrinsics, depth maps, confidences) may be `None` depending on the model. The factory pattern allows easy switching between models while maintaining the same interface.

Further details [here](pyslam/scene_from_views/README.md).

#### Evaluating scene-from-views models

The `main_evaluation_scene_from_views.py` script runs a set of scene-from-views models on frame sets of datasets with ground truth and compares their results. Each model runs in its own process on each frame set, and an out-of-memory error or a crash fails only that run. The main input is an evaluation configuration file (e.g., `pyslam/evaluation/scene_from_views/configs/evaluation_tum.json`) that lists the datasets (in the format of the dataset blocks of `config.yaml`), the frame sets (start frame, number of frames, stride), the models (one-shot `reconstruct()`, or an `incremental`/`streaming` session) and the metric parameters.
```bash
./main_evaluation_scene_from_views.py -c pyslam/evaluation/scene_from_views/configs/evaluation_tum.json
./main_evaluation_scene_from_views.py --methods VGGT SOLV3R    # only some models
./main_evaluation_scene_from_views.py --dry-run                # list the runs
```
- Camera poses: ATE RMSE after Sim(3) alignment (with evo, as in the SLAM evaluation), pairwise relative rotation and translation-direction errors, RRA/RTA and AUC@30. For sessions, the pose each view got on arrival is also scored (`online_*`).
- 3D reconstruction: the estimated point cloud is moved into the ground-truth frame with the trajectory alignment and compared with the point cloud of the ground-truth depth maps (accuracy, completeness, Chamfer distance, F-score at 2 and 5 cm), also after an ICP refinement (`icp_*`).
- Reports: `report.csv`, `report.md` and `report.html`, and plots of the metrics against the number of views, in `results/eval_scene_from_views_<date>/`. An interrupted evaluation can be resumed with `-o <output folder>`; the finished runs are skipped.

### Benchmarking and regression checks

The [benchmarking](./benchmarking/README.md) folder is for development, not for comparing methods. The evaluation scripts above measure how accurate a method is and write HTML/PDF reports. The benchmarking tools check whether a code change made pySLAM slower or less accurate.

- Short, bounded runs: image-pair micro-benchmarks of the visual models per feature tracker preset and device, truncated headless `main_slam.py` runs, camera-model replays.
- Metrics: mainly timings, memory, tracking states and map size, plus ATE as a sanity check.
- Output: JSON with machine info and provenance; no HTML report. The `compare_*` and regression scripts compare a baseline against a candidate (for example, two git revisions) and exit non-zero on a regression.
- They are not part of the pytest suite: they need datasets or prefetched weights (sometimes a GPU) and take minutes.

---

## Supported components and models
### Supported local features

See [visual features, matchers and loop-closure descriptors](./docs/visual_features.md) for how classic and learned models are selected, installed and licensed, and for the full model catalog.

At present time, the following feature **detectors** are supported: 
* *[FAST](https://www.edwardrosten.com/work/fast.html)*  
* *[Good features to track](https://ieeexplore.ieee.org/document/323794)* 
* *[ORB](http://www.willowgarage.com/sites/default/files/orb_final.pdf)*  
* *[ORB2](https://github.com/raulmur/ORB_SLAM2)* (improvements of ORB-SLAM2 to ORB detector) 
* *[SIFT](https://www.cs.ubc.ca/~lowe/papers/iccv99.pdf)*   
* *[SURF](http://people.ee.ethz.ch/~surf/eccv06.pdf)*   
* *[KAZE](https://www.doc.ic.ac.uk/~ajd/Publications/alcantarilla_etal_eccv2012.pdf)*
* *[AKAZE](http://www.bmva.org/bmvc/2013/Papers/paper0013/paper0013.pdf)* 
* *[BRISK](http://www.margaritachli.com/papers/ICCV2011paper.pdf)*  
* *[AGAST](http://www.i6.in.tum.de/Main/ResearchAgast)*
* *[MSER](http://cmp.felk.cvut.cz/~matas/papers/matas-bmvc02.pdf)*
* *MSD* (maximal self-dissimilarities; it may not work with every OpenCV build)
* *[StarDector/CenSurE](https://link.springer.com/content/pdf/10.1007%2F978-3-540-88693-8_8.pdf)*
* *[Harris-Laplace](https://www.robots.ox.ac.uk/~vgg/research/affine/det_eval_files/mikolajczyk_ijcv2004.pdf)* 
* *[SuperPoint](https://github.com/MagicLeapResearch/SuperPointPretrainedNetwork)*
* *[D2-Net](https://github.com/mihaidusmanu/d2-net)*
* *[DELF](https://github.com/tensorflow/models/tree/master/research/delf)*
* *[Contextdesc](https://github.com/lzx551402/contextdesc)*
* *[LFNet](https://github.com/vcg-uvic/lf-net-release)*
* *[R2D2](https://github.com/naver/r2d2)*
* *[Key.Net](https://github.com/axelBarroso/Key.Net)*
* *[DISK](https://arxiv.org/abs/2006.13566)*
* *[ALIKED](https://arxiv.org/abs/2304.03608)*
* *[Xfeat](https://arxiv.org/abs/2404.19174)*
* *[KeyNetAffNetHardNet](https://github.com/axelBarroso/Key.Net)* (KeyNet detector + AffNet + HardNet descriptor).
* *[DeDoDe v2](https://github.com/Parskatt/DeDoDe)* (DeDoDe v2 detector + DeDoDe descriptor, via kornia).
* *[RDD](https://github.com/xtcpete/rdd)* (deformable-transformer detector + descriptor).

The following feature **descriptors** are supported: 
* *[ORB](http://www.willowgarage.com/sites/default/files/orb_final.pdf)*  
* *[ORB2](https://github.com/raulmur/ORB_SLAM2)* (ORB-SLAM2 extractor)
* *[SIFT](https://www.cs.ubc.ca/~lowe/papers/iccv99.pdf)*
* *[ROOT SIFT](https://www.robots.ox.ac.uk/~vgg/publications/2012/Arandjelovic12/arandjelovic12.pdf)*
* *[SURF](http://people.ee.ethz.ch/~surf/eccv06.pdf)*    
* *[KAZE](https://www.doc.ic.ac.uk/~ajd/Publications/alcantarilla_etal_eccv2012.pdf)*
* *[AKAZE](http://www.bmva.org/bmvc/2013/Papers/paper0013/paper0013.pdf)* 
* *[BRISK](http://www.margaritachli.com/papers/ICCV2011paper.pdf)*     
* *[FREAK](https://www.researchgate.net/publication/258848394_FREAK_Fast_retina_keypoint)* 
* *[SuperPoint](https://github.com/MagicLeapResearch/SuperPointPretrainedNetwork)*
* *[Tfeat](https://github.com/vbalnt/tfeat)*
* *[BOOST_DESC](https://www.labri.fr/perso/vlepetit/pubs/trzcinski_pami15.pdf)*
* *[DAISY](https://ieeexplore.ieee.org/document/4815264)*
* *[LATCH](https://arxiv.org/abs/1501.03719)*
* *[LUCID](https://pdfs.semanticscholar.org/85bd/560cdcbd4f3c24a43678284f485eb2d712d7.pdf)*
* *[VGG](https://www.robots.ox.ac.uk/~vedaldi/assets/pubs/simonyan14learning.pdf)*
* *[Hardnet](https://github.com/DagnyT/hardnet.git)*
* *[GeoDesc](https://github.com/lzx551402/geodesc.git)*
* *[SOSNet](https://github.com/yuruntian/SOSNet.git)*
* *[L2Net](https://github.com/yuruntian/L2-Net)*
* *[Log-polar descriptor](https://github.com/cvlab-epfl/log-polar-descriptors)*
* *[D2-Net](https://github.com/mihaidusmanu/d2-net)*
* *[DELF](https://github.com/tensorflow/models/tree/master/research/delf)*
* *[Contextdesc](https://github.com/lzx551402/contextdesc)*
* *[LFNet](https://github.com/vcg-uvic/lf-net-release)*
* *[R2D2](https://github.com/naver/r2d2)*
* *[Key.Net](https://github.com/axelBarroso/Key.Net)* (Key.Net detector + HardNet descriptor)
* *[BEBLID](https://raw.githubusercontent.com/iago-suarez/BEBLID/master/BEBLID_Boosted_Efficient_Binary_Local_Image_Descriptor.pdf)*
* *[DISK](https://arxiv.org/abs/2006.13566)*
* *[ALIKED](https://arxiv.org/abs/2304.03608)*
* *[LightGlue SIFT](https://github.com/cvg/LightGlue)* (SIFT configured for LightGlue)
* *[Xfeat](https://arxiv.org/abs/2404.19174)*
* *[KeyNetAffNetHardNet](https://github.com/axelBarroso/Key.Net)* (KeyNet detector + AffNet + HardNet descriptor).
* *[DeDoDe v2](https://github.com/Parskatt/DeDoDe)* (DeDoDe v2 detector + DeDoDe descriptor, via kornia).
* *[RDD](https://github.com/xtcpete/rdd)* (deformable-transformer detector + descriptor).
  
For more information, refer to [pyslam/local_features/feature_types.py](pyslam/local_features/feature_types.py) file. Some of the local features consist of a *joint detector-descriptor*. You can start playing with the supported local features by taking a look at `examples/cv/example_feature_manager.py` and `main_feature_matching.py`.

In both the scripts `main_vo.py` and `main_slam.py`, you can create your preferred detector-descritor configuration and feed it to the function `feature_tracker_factory()`. Some ready-to-use configurations are already available in the file [pyslam/local_features/feature_tracker_configs.py](pyslam/local_features/feature_tracker_configs.py)

The function `feature_tracker_factory()` can be found in the file `pyslam/local_features/feature_tracker.py`. Take a look at the file `pyslam/local_features/feature_manager.py` for further details.

**N.B.**: You just need a *single* python environment to be able to work with all the [supported local features](#supported-local-features)!


### Supported matchers 

* *BF*: Brute force matcher on descriptors (with KNN).
* *[FLANN](https://www.semanticscholar.org/paper/Fast-Approximate-Nearest-Neighbors-with-Automatic-Muja-Lowe/35d81066cb1369acf4b6c5117fcbb862be2af350)* 
* *[XFeat](https://arxiv.org/abs/2404.19174)*      
* *[LightGlue](https://arxiv.org/abs/2306.13643)*
* *[FlexGlue](https://github.com/cvg/FlexGlue)*: matches the keypoints of any detector (e.g. ALIKED, SuperPoint, ORB2) through dense DINOv3 features, without reading their descriptors (see [here](./docs/visual_features.md#keypoint-matcher-flexglue))
* *[LoFTR](https://arxiv.org/abs/2104.00680)*
* *[MASt3R](https://arxiv.org/abs/2406.09756)*
* *[RoMa](https://github.com/Parskatt/RoMa)* and *tiny-RoMa* (dense, detector-free)
  
See the file `pyslam/local_features/feature_matcher.py` for further details.


### Supported global descriptors and local descriptor aggregation methods

##### Local descriptor aggregation methods

* Bag of Words (BoW): [DBoW2](https://github.com/dorian3d/DBoW2), [DBoW3](https://github.com/rmsalinas/DBow3)  [[paper](https://doi.org/10.1109/TRO.2012.2197158)]
* Vector of Locally Aggregated Descriptors: [VLAD](https://www.vlfeat.org/api/vlad.html)  [[paper](https://doi.org/10.1109/CVPR.2010.5540039)] 
* Incremental Bags of Binary Words ([iBoW](https://github.com/emiliofidalgo/ibow-lcd)) via Online Binary Image Index ([OBIndex2](https://github.com/emiliofidalgo/obindex2))  [[paper](https://doi.org/10.1109/LRA.2018.2849609)]
* Hyperdimensional Computing: [HDC](https://www.tu-chemnitz.de/etit/proaut/hdc_desc)  [[paper](https://openaccess.thecvf.com/content/CVPR2021/html/Neubert_Hyperdimensional_Computing_as_a_Framework_for_Systematic_Aggregation_of_Image_CVPR_2021_paper.html)]


**NOTE**: *iBoW* and *OBIndex2* incrementally build a binary image index and do not need a prebuilt vocabulary. In the implemented classes, when needed, the input non-binary local descriptors are transparently transformed into binary descriptors.

##### Global descriptors

Also referred to as *holistic descriptors*:

* [SAD](https://ieeexplore.ieee.org/document/6224623)
* [AlexNet](https://github.com/BVLC/caffe/tree/master/models/bvlc_alexnet)
* [NetVLAD](https://www.di.ens.fr/willow/research/netvlad/)
* [HDC-DELF](https://www.tu-chemnitz.de/etit/proaut/hdc_desc)
* [CosPlace](https://github.com/gmberton/CosPlace)
* [EigenPlaces](https://github.com/gmberton/EigenPlaces)
* [Megaloc](https://github.com/gmberton/MegaLoc)
* [SALAD](https://github.com/serizba/salad)
* [BoQ](https://github.com/amaralibey/Bag-of-Queries)


Different [loop closing methods](#loop-closing-and-relocalization) are available. These combines the above aggregation methods and global descriptors.
See the file [pyslam/loop_closing/loop_detector_configs.py](pyslam/loop_closing/loop_detector_configs.py) for further details.


### Supported depth prediction models

Both monocular and stereo depth prediction models are available. SGBM algorithm has been included as a classic reference approach. 

* [SGBM](https://ieeexplore.ieee.org/document/4359315): Depth SGBM from OpenCV (Stereo, classic approach)
* [Depth-Pro](https://arxiv.org/abs/2410.02073) (Monocular)
* [Depth Pro 2](https://arxiv.org/abs/2611.26603) (Monocular, optionally temporally consistent over video). Weights are licensed for non-commercial research only.
* [DepthAnythingV2](https://arxiv.org/abs/2406.09414) (Monocular)
* [DepthAnythingV3](https://arxiv.org/abs/2511.10647) (Monocular)
* [RAFT-Stereo](https://arxiv.org/abs/2109.07547) (Stereo)
* [CREStereo](https://arxiv.org/abs/2203.11483) (Stereo)
* [MASt3R](https://arxiv.org/abs/2406.09756) (Stereo/Monocular)
* [MV-DUSt3R](https://arxiv.org/abs/2412.06974) (Stereo/Monocular)

### Supported volumetric mapping methods

* A C++ template-based voxel grid implementation leverages parallel spatial hashing, supporting both direct voxel hashing and indirect voxel-block hashing strategies. Parallel execution is managed using TBB, and the design accommodates both simple and semantic voxels. Further information about the volumetric grid models is available [here](./cpp/modules/volumetric/README.md).
* [TSDF](https://arxiv.org/pdf/2110.00511) (Truncated Signed Distance Function) with voxel block grid (parallel spatial hashing)
* Incremental 3D Gaussian Splatting. See [here](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) and [MonoGS](https://arxiv.org/abs/2312.06741) for a description of its backend.



### Supported semantic segmentation methods

- [DeepLabv3](https://arxiv.org/abs/1706.05587): from `torchvision`, pre-trained on COCO/VOC
- [Segformer](https://arxiv.org/abs/2105.15203): from `transformers`, pre-trained on Cityscapes or ADE20k
- [CLIP](https://arxiv.org/abs/2212.09506): from `f3rm` package for open-vocabulary support
- [EOV-Seg](https://github.com/nhw649/EOV-Seg): [_"EOV-Seg: Efficient Open-Vocabulary Panoptic Segmentation"_](https://arxiv.org/abs/2412.08628)
- [Detic](https://github.com/facebookresearch/Detic): [_"Detecting Twenty-thousand Classes using Image-level Supervision"_](https://arxiv.org/abs/2201.02605)
- [ODISE](https://github.com/NVlabs/ODISE): [_"Open-Vocabulary Panoptic Segmentation with Text-to-Image Diffusion Models"_](https://arxiv.org/abs/2303.04803)
- [RF-DETR](https://github.com/roboflow/rf-detr.git): [_"RF-DETR: Neural Architecture Search for Real-Time Detection Transformers"_](https://arxiv.org/abs/2511.09554)


### Supported models for feed-forward inference of 3D scenes from multiple images

* [DUSt3R](https://arxiv.org/abs/2312.14132): Geometric 3D Vision Made Easy 
* [MASt3R](https://arxiv.org/abs/2406.09756): Grounding Image Matching in 3D with MASt3R 
* [Depth Anything V3](https://arxiv.org/abs/2511.10647): Recovering the Visual Space from Any Views
* [MVDust3r](https://github.com/naver/mvdust3r): Multi-view DUSt3R variant
* [VGGT](https://github.com/facebookresearch/vggt): Visual Geometry Grounded Transformer
* [Robust VGGT](https://github.com/cvlab-kaist/RobustVGGT.git): Emergent Outlier View Rejection in Visual Geometry Grounded Transformers
* [SOLV3R](https://arxiv.org/abs/2611.02857): 3D Looped Transformer as a Multi-view Solver
* [LoopMap](https://arxiv.org/abs/2612.10865): Structure-from-Motion by Looping a Feedforward Transformer

See [here](./docs/scene_from_views.md) for further details about `SceneFromViews` architecture. 

--- 

## Configuration 

### Main configuration file

Refer to [this section](#selecting-a-dataset-and-different-configuration-parameters) for how to update the main configuration file [config.yaml](./config.yaml) and affect the configuration parameters in [pyslam/config_parameters.py](./pyslam/config_parameters.py).

### Datasets

The following datasets are supported:

| Dataset                                                                                                                                      | type in `config.yaml`        |
| -------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------- |
| [KITTI odometry data set (grayscale, 22 GB)](http://www.cvlibs.net/datasets/kitti/eval_odometry.php)                                         | `type: KITTI_DATASET`        |
| [TUM dataset](https://vision.in.tum.de/data/datasets/rgbd-dataset/download)                                                                  | `type: TUM_DATASET`          |
| [TUM-VI dataset](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset)                                                               | `type: TUM_VI_DATASET`       |
| [ICL-NUIM dataset](https://www.doc.ic.ac.uk/~ahanda/VaFRIC/iclnuim.html)                                                                     | `type: ICL_NUIM_DATASET`     |
| [EUROC dataset](https://projects.asl.ethz.ch/datasets/euroc-mav/)                                                                            | `type: EUROC_DATASET`        |
| [REPLICA dataset](https://github.com/facebookresearch/Replica-Dataset)                                                                       | `type: REPLICA_DATASET`      |
| [TARTANAIR dataset](https://theairlab.org/tartanair-dataset/)                                                                                | `type: TARTANAIR_DATASET`    |
| [SEVEN_SCENES dataset](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/)                                             | `type: SEVEN_SCENES_DATASET` |
| [NEURAL_RGBD dataset](https://github.com/dazinovic/neural-rgbd-surface-reconstruction)                                                       | `type: NEURAL_RGBD_DATASET`  |
| [ROVER dataset](https://iis-esslingen.github.io/rover/)                                                                                      | `type: ROVER_DATASET`        |
| [ScanNet dataset](http://www.scan-net.org/)                                                                                                  | `type: SCANNET_DATASET`      |
| [CLIO dataset](https://github.com/MIT-SPARK/Clio)                                                                                            | `type: CLIO_DATASET`         |
| [ROS1  bags](https://wiki.ros.org/Bags)                                                                                                      | `type: ROS1BAG_DATASET`      |
| [ROS2  bags](https://docs.ros.org/en/foxy/Tutorials/Beginner-CLI-Tools/Recording-And-Playing-Back-Data/Recording-And-Playing-Back-Data.html) | `type: ROS2BAG_DATASET`      |
| [MCAP file](https://foxglove.dev/blog/introducing-the-mcap-file-format)                                                                      | `type: MCAP_DATASET`         |
| Video file                                                                                                                                   | `type: VIDEO_DATASET`        |
| Folder of images                                                                                                                             | `type: FOLDER_DATASET`       |



Use the download scripts available in the folder `scripts` to download some of the following datasets.

File-based datasets automatically prefetch decoded images using the optional C++ `data_thread_reader` module. See [Dataset image prefetching](./cpp/modules/data_thread_reader/README.md) for supported readers, build instructions, memory behavior, and the `PYSLAM_DISABLE_IMAGE_PREFETCH=1` switch.

#### KITTI Datasets

pySLAM code expects the following structure in the specified KITTI path folder (specified in the section `KITTI_DATASET` of the file `config.yaml`). : 
```bash
├── sequences
    ├── 00
    ...
    ├── 21
├── poses
    ├── 00.txt
        ...
    ├── 10.txt
```
1. Download the dataset (grayscale images) from http://www.cvlibs.net/datasets/kitti/eval_odometry.php and prepare the KITTI folder as specified above

2. Select the corresponding calibration settings file (section `KITTI_DATASET: settings:` in the file `config.yaml`)


#### TUM Datasets 

pySLAM code expects a file `associations.txt` in each TUM dataset folder (specified in the section `TUM_DATASET:` of the file `config.yaml`). 

1. Download a sequence from http://vision.in.tum.de/data/datasets/rgbd-dataset/download and uncompress it.
2. Associate RGB images and depth images using the python script [associate.py](http://vision.in.tum.de/data/datasets/rgbd-dataset/tools). You can generate your `associations.txt` file by executing:
    ```bash
    python associate.py PATH_TO_SEQUENCE/rgb.txt PATH_TO_SEQUENCE/depth.txt > associations.txt      # pay attention to the order!
    ```
3. Select the corresponding calibration settings file (section `TUM_DATASET: settings:` in the file `config.yaml`).


#### TUM-VI Datasets

pySLAM reads the 512×512 TUM-VI image sequences. IMU measurements are not used. Each sequence folder (the `name` field under `TUM_VI_DATASET` in `config.yaml`) is expected to contain:

```text
mav0/cam0/data.csv
mav0/cam0/data/<timestamp>.png
mav0/cam1/data.csv
mav0/cam1/data/<timestamp>.png
mav0/mocap0/data.csv
```

1. Download a 512×512 sequence from https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset and uncompress it under `TUM_VI_DATASET: base_path`.
2. Set `DATASET.type: TUM_VI_DATASET` in `config.yaml`. Set `sensor_type` to `stereo` or `mono`, and `stereo_mode` to `native` (original Kannala–Brandt images) or `rectified` (fisheye images remapped to pinhole stereo). For monocular fisheye tracking use `sensor_type: mono` and `stereo_mode: native`.
3. Select `settings/TUM_VI.yaml` (`TUM_VI_DATASET: settings:`). With `groundtruth_file: auto`, mocap poses are converted to the tracking camera. See [TUM-VI](./docs/tum-vi.md) for calibration, rectification, and ground-truth conversion.


#### ICL-NUIM Datasets 

You can download the dataset [here](https://www.doc.ic.ac.uk/~ahanda/VaFRIC/iclnuim.html). Follow the same instructions provided for the TUM datasets. 


#### EuRoC Datasets

1. Download a sequence (ASL format) from http://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets (check this direct [link](http://robotics.ethz.ch/~asl-datasets/ijrr_euroc_mav_dataset/))
2. Use the script `pyslam/io/generate_euroc_groundtruths_as_tum.sh` to generate the TUM-like groundtruth files `path + '/' + name + '/mav0/state_groundtruth_estimate0/data.tum'` that are required by the `EurocGroundTruth` class.
3. Select the corresponding calibration settings file (section `EUROC_DATASET: settings:` in the file `config.yaml`).


#### Replica Datasets

1. You can download the zip file containing all the sequences by running:    
   `wget https://cvg-data.inf.ethz.ch/nice-slam/data/Replica.zip`    
2. Then, uncompress it and deploy the files as you wish.
3. Select the corresponding calibration settings file (section `REPLICA_DATASET: settings:` in the file `config.yaml`).


#### Tartanair Datasets

1. You can download the datasets from https://theairlab.org/tartanair-dataset/     
2. Then, uncompress them and deploy the files as you wish.
3. Select the corresponding calibration settings file (section `TARTANAIR_DATASET: settings:` in the file `config.yaml`).

#### 7 Scenes dataset 

To download the dataset follow the instructions at https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/. Select the section `SEVEN_SCENES_DATASET: settings:` in the file `config.yaml`. A calibration file `settings/SEVEN_SCENES.yaml` is already available.

#### Neural RGBD dataset 

To download the dataset follow the instructions at https://github.com/dazinovic/neural-rgbd-surface-reconstruction. Select the section `NEURAL_RGBD_DATASET: settings:` in the file `config.yaml`. A calibration file `settings/NEURAL_RGBD.yaml` is already available.

#### Rover dataset 

To download the dataset follow the instructions at https://iis-esslingen.github.io/rover/. Select the section `ROVER_DATASET: settings:` in the file `config.yaml`. A calibration file for the `d435i` camera is already available: `settings/ROVER_d435i.yaml`. Additional camera models support model-aware sparse tracking and RGB-D; see [Camera models](./cpp/modules/camera_models/README.md#integration-status) for conventions and limits.

#### ScanNet Datasets

You can download the datasets following instructions in http://www.scan-net.org/.  There are two versions you can download: 
- A subset of pre-processed data termed as `tasks/scannet_frames_2k`: this version is smaller, and more generally available for training neural networks. However, it only includes one frame out of each 100, which makes it unusable for SLAM. The labels are processed by mapping them from the original Scannet label annotations to NYU40.
- The raw data: this version is the one used for SLAM. You can download the whole dataset (TBs of data) or specific scenes. A common approach for evaluation of semantic mapping is to use the `scannetv2_val.txt` scenes. For downloading and processing the data, you can use the following [repository](https://github.com/dvdmc/scannet-processing) as the original Scannet repository is tested under Python 2.7 and doesn't support batch downloading of scenes.
1. Once you have the `color`, `depth`, `pose`, and (optional for semantic mapping) `label` folders, you should place them following `{path_to_scannet}/scans/{scene_name}/[color, depth, pose, label]`. Then, configure the `base_path` and `name` in the file `config.yaml`.
2.  Select the corresponding calibration settings file (section `SCANNET_DATASET: settings:` in the file `config.yaml`). NOTE: the RGB images are rescaled to match the depth image. The current intrinsic parameters in the existing calibration file reflect that.

#### CLIO Datasets

pySLAM supports the RGB-D sequences released with [Clio](https://github.com/MIT-SPARK/Clio) (Hydra/Clio scene-graph mapping). Each scene is expected to follow this layout under `{base_path}/{name}/`:

```
images/rgb_{id}.jpg
depth/depth_{id}.png
sparse/0/images.bin          # COLMAP sparse model (optional reference poses)
*.bag                        # ROS1 recording (used for fps auto-detection and metric odometry)
```

1. Download or prepare a CLIO scene and set `base_path` and `name` in the `CLIO_DATASET` section of `config.yaml`.
2. Select the calibration settings file (`CLIO_DATASET: settings: settings/CLIO.yaml`). Depth maps are stored as `uint16` in **millimeters** (`DepthMapFactor: 1000.0`).
3. Set `sensor_type: rgbd` (or `mono` if depth is unavailable).
4. Set `groundtruth_file: auto` to load a **reference trajectory** for evaluation and visualization (not independent motion-capture GT). By default, pySLAM prefers metric poses from the scene ROS1 bag topic `/dominic/forward/colmap_odom`; if the bag is missing, it falls back to COLMAP `sparse/0` poses (typically up-to-scale). Use `clio_reference_poses: auto | bag | sparse` to override this choice.
5. Playback rate is auto-detected from the bag when present (~7.5 Hz on the office scene); you can override it with `fps` in `config.yaml` or `Camera.fps` in the settings file.

When the reference trajectory is non-metric (COLMAP sparse), pySLAM automatically uses Sim(3) alignment for the ground-truth overlay and ATE metrics.

#### ROS1 bags

1. Source the main ROS1 `setup.bash` after you have sourced the `pyslam` python environment.
2. Set the paths and `ROS1BAG_DATASET: ros_parameters` in the file `config.yaml`.
3. Select/prepare the corresponding calibration settings file (section `ROS1BAG_DATASET: settings:` in the file `config.yaml`). See the available yaml files in the folder `Settings` as an example.


#### ROS2 bags

1. Source the main ROS2 `setup.bash` after you have sourced the `pyslam` python environment.
2. Set the paths and `ROS2BAG_DATASET: ros_parameters` in the file `config.yaml`.
3. Select/prepare the corresponding calibration settings file (section `ROS2BAG_DATASET: settings:` in the file `config.yaml`). See the available yaml files in the folder `Settings` as an example.

#### MCAP files

A concise introduction of the `mcap` format is available [here](https://foxglove.dev/blog/introducing-the-mcap-file-format). These files can be also recorded and played-back by using ROS2 tools.  

#### Video and Folder Datasets

You can use the `VIDEO_DATASET` and `FOLDER_DATASET` types to read generic video files and image folders (specifying a glob pattern), respectively. A companion ground truth file can be set in the simple format type: Refer to the class `SimpleGroundTruth` in `pyslam/io/ground_truth.py` and check the script `pyslam/io/convert_groundtruth_to_simple.py`.  

--- 
### Camera Settings

TUM-VI visual mono and stereo are available with native Kannala–Brandt images or cached fisheye rectification. See [TUM-VI setup and calibration](./docs/tum-vi.md).

The folder `settings` contains the camera settings files which can be used for testing the code. These are the same used in the framework [ORB-SLAM2](https://github.com/raulmur/ORB_SLAM2). You can easily modify one of those files for creating your own new calibration file (for your new datasets).

A file that does not set `Camera.type` keeps the linear pinhole: `Camera.k1` … `Camera.k3` are used to undistort keypoints, and projection stays `K * (x/z, y/z)`. Set `Camera.type` to `kannala_brandt4`, `pinhole_radtan8`, or `double_sphere` to project detected pixels with that model. Rectified stereo retains pinhole geometry; native TUM-VI stereo uses the calibrated fisheye rig. Sim(3) uses undistorted coordinates. See [Camera models](./cpp/modules/camera_models/README.md) for parameters and pixel conventions.

New-model sparse tracking uses native analytic factors and consistent raw-pixel measurements. See the [integration status](./cpp/modules/camera_models/README.md#integration-status), [where the code lives](./cpp/modules/camera_models/README.md#where-the-code-lives), and [TUM-VI stereo modes](./docs/tum-vi.md).

In order to calibrate your camera, you can use the scripts in the folder `calibration`. In particular: 
1. Use the script `grab_chessboard_images.py` to collect a sequence of images where the chessboard can be detected (set the chessboard size therein, you can use the calibration pattern `calib_pattern.pdf` in the same folder) 
2. Use the script `calibrate.py` to process the collected images and compute the calibration parameters (set the chessboard size therein)

For more information on the calibration process, see this [tutorial](https://learnopencv.com/camera-calibration-using-opencv/) or this other [link](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html). 

If you want to **use your camera**, you have to:
* Calibrate it and configure [WEBCAM.yaml](./settings/WEBCAM.yaml) accordingly
* Record a video (for instance, by using `save_video.py` in the folder `calibration`)
* Configure the `VIDEO_DATASET` section of `config.yaml` in order to point to your recorded video.

--- 
## References



- ["pySLAM: An Open-Source, Modular, and Extensible Framework for SLAM"](./docs/tex/document.pdf), *Luigi Freda*
- [_"pySLAM and slamplay: Modular, Extensible SLAM Tools for Rapid Prototyping and Integration"_](https://docs.google.com/presentation/d/e/2PACX-1vSHoOR5-oiL7yDkowOe3mCbPvq4-qZzmWWZFswvCEiSMLkyUQoXgoODiG4GZL8pMpKTqqJUZ3auk0T-/pub?start=false&loop=false&delayms=3000), *Luigi Freda*
RSS 2025 Workshop: _Unifying Visual SLAM_ [[recorded talk](https://www.youtube.com/watch?v=OsS4XzVDSj4)]
- ["Semantic pySLAM: Unifying semantic mapping approaches under the same framework"](./docs/pyslam-semantic.pdf), *David Morilla-Cabello*, *Eduardo Montijano*  
RSS 2025 Workshop: _Unifying Visual SLAM_


Suggested books:
* *[Multiple View Geometry in Computer Vision](https://www.robots.ox.ac.uk/~vgg/hzbook/)* by Richard Hartley and Andrew Zisserman
* *[An Invitation to 3-D Vision](https://link.springer.com/book/10.1007/978-0-387-21779-6)* by Yi-Ma, Stefano Soatto, Jana Kosecka, S. Shankar Sastry 
* *[State Estimation for Robotics](http://asrl.utias.utoronto.ca/~tdb/)* by Timothy D. Barfoot
* *[Computer Vision: Algorithms and Applications](http://szeliski.org/Book/)*, by Richard Szeliski 
* *[Introduction to Visual SLAM](https://link.springer.com/book/10.1007/978-981-16-4939-4)* by Xiang Gao, Tao Zhang
* *[Deep Learning](http://www.deeplearningbook.org/lecture_slides.html)*, by Ian Goodfellow, Yoshua Bengio and Aaron Courville
* *[Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/index.html)*, By Michael Nielsen 
* *[SLAM Handbook](https://github.com/SLAM-Handbook-contributors/slam-handbook-public-release)*

Suggested material:
* *[Vision Algorithms for Mobile Robotics](http://rpg.ifi.uzh.ch/teaching.html)* by Davide Scaramuzza 
* *[CS 682 Computer Vision](http://cs.gmu.edu/~kosecka/cs682.html)* by Jana Kosecka   
* *[ORB-SLAM: a Versatile and Accurate Monocular SLAM System](http://webdiis.unizar.es/~raulmur/MurMontielTardosTRO15.pdf)* by R. Mur-Artal, J. M. M. Montiel, and J. D. Tardos
* *[Double Window Optimisation for Constant Time Visual SLAM](http://hauke.strasdat.net/files/strasdat2011iccv.pdf)* by H. Strasdat, A. J. Davison, J.M.M. Montiel, K. Konolige
* *[The Role of Wide Baseline Stereo in the Deep Learning World](https://ducha-aiki.github.io/wide-baseline-stereo-blog/2020/03/27/intro.html)* by Dmytro Mishkin
* *[To Learn or Not to Learn: Visual Localization from Essential Matrices](https://arxiv.org/abs/1908.01293)* by Qunjie Zhou, Torsten Sattler, Marc Pollefeys, Laura Leal-Taixe
* *[Awesome local-global descriptors](https://github.com/shamangary/awesome-local-global-descriptor)* repository 
* *[Introduction to Feature Matching Using Neural Networks](https://learnopencv.com/feature-matching/)*
* *[Visual Place Recognition: A Tutorial](https://arxiv.org/pdf/2303.03281)*
* *[Bags of Binary Words for Fast Place Recognition in Image Sequences](http://doriangalvez.com/papers/GalvezTRO12.pdf)*

Moreover, you may want to have a look at the OpenCV [guide](https://docs.opencv.org/4.x/index.html) or [tutorials](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html).  

---
## Credits 

* [Pangolin](https://github.com/stevenlovegrove/Pangolin) 
* [g2opy](https://github.com/uoip/g2opy)
* [ORBSLAM2](https://github.com/raulmur/ORB_SLAM2)
* [SuperPointPretrainedNetwork](https://github.com/MagicLeapResearch/SuperPointPretrainedNetwork)
* [Tfeat](https://github.com/vbalnt/tfeat)
* [Image Matching Benchmark Baselines](https://github.com/vcg-uvic/image-matching-benchmark-baselines)
* [Hardnet](https://github.com/DagnyT/hardnet.git)
* [GeoDesc](https://github.com/lzx551402/geodesc.git)
* [SOSNet](https://github.com/yuruntian/SOSNet.git)
* [L2Net](https://github.com/yuruntian/L2-Net)
* [Log-polar descriptor](https://github.com/cvlab-epfl/log-polar-descriptors)
* [D2-Net](https://github.com/mihaidusmanu/d2-net)
* [DELF](https://github.com/tensorflow/models/blob/master/research/delf/INSTALL_INSTRUCTIONS.md)
* [Contextdesc](https://github.com/lzx551402/contextdesc)
* [LFNet](https://github.com/vcg-uvic/lf-net-release)
* [R2D2](https://github.com/naver/r2d2)
* [BEBLID](https://raw.githubusercontent.com/iago-suarez/BEBLID/master/BEBLID_Boosted_Efficient_Binary_Local_Image_Descriptor.pdf)
* [DISK](https://arxiv.org/abs/2006.13566)
* [Xfeat](https://arxiv.org/abs/2404.19174)
* [LightGlue](https://arxiv.org/abs/2306.13643)
* [Key.Net](https://github.com/axelBarroso/Key.Net)
* [Twitchslam](https://github.com/geohot/twitchslam)
* [MonoVO](https://github.com/uoip/monoVO-python)
* [VPR_Tutorial](https://github.com/stschubert/VPR_Tutorial.git)
* [DepthAnythingV2](https://github.com/DepthAnything/Depth-Anything-V2)
* [DepthAnythingV3](https://github.com/ByteDance-Seed/Depth-Anything-3)
* [DepthPro](https://github.com/apple/ml-depth-pro)
* [DepthPro2](https://github.com/apple-aiml-research/ml-depth-pro-2)
* [RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo)
* [CREStereo](https://github.com/megvii-research/CREStereo) and [CREStereo-Pytorch](https://github.com/ibaiGorordo/CREStereo-Pytorch)
* [MonoGS](https://github.com/muskie82/MonoGS)
* [mast3r](https://github.com/naver/mast3r)
* [mvdust3r](https://github.com/facebookresearch/mvdust3r)
* [MegaLoc](https://github.com/gmberton/MegaLoc)
* [DeDoDe](https://github.com/Parskatt/DeDoDe)
* [RDD](https://github.com/xtcpete/rdd)
* [RoMa](https://github.com/Parskatt/RoMa)
* [FlexGlue](https://github.com/cvg/FlexGlue)
* [SALAD](https://github.com/serizba/salad)
* [Bag-of-Queries (BoQ)](https://github.com/amaralibey/Bag-of-Queries)
* [VGGT](https://github.com/facebookresearch/vggt.git) and [Robust VGGT](https://github.com/cvlab-kaist/RobustVGGT.git)
* [MAST3R](https://github.com/naver/mast3r) 
* [EOV-Seg](https://github.com/nhw649/EOV-Seg.git)
* [ODISE](https://github.com/NVlabs/ODISE.git)
* [RF-DETR](https://github.com/roboflow/rf-detr.git)
* [Detic](https://github.com/facebookresearch/Detic.git)
* [Detectron2](https://github.com/facebookresearch/detectron2.git)
* [Nanoflann](https://github.com/jlblancoc/nanoflann)
* Many thanks to [Anathonic](https://github.com/anathonic) for adding the first version of the trajectory-saving feature and for the nice comparison notebook: [pySLAM vs ORB-SLAM3](https://github.com/anathonic/Trajectory-Comparison-ORB-SLAM3-pySLAM/blob/main/trajectories_comparison.ipynb).
* Many thanks to [David Morilla Cabello](https://github.com/dvdmc) for creating the first version of [sparse semantic mapping](./docs/semantics.md) in pySLAM.

---
## License 

pySLAM is released under [GPLv3 license](./LICENSE). pySLAM contains some modified libraries, each one coming with its license. Where nothing is specified, a GPLv3 license applies to the software.

Some integrated models come with their own, more restrictive terms: *SuperPoint*, *R2D2*, *LF-Net* and *MASt3R* are restricted to non-commercial or research use (SuperPoint's terms also apply when it is paired with LightGlue), *ContextDesc*, *SOSNet* and the *L2-Net* weights come from repositories without a license, and *SURF* is a patented algorithm. Check the license column of the [model catalog](./docs/visual_features.md#model-catalog) before any commercial use or redistribution.

If you use pySLAM in your projects, please cite this document:
["pySLAM: An Open-Source, Modular, and Extensible Framework for SLAM"](https://arxiv.org/abs/2502.11955), *Luigi Freda*      
You may find an **updated version** of this document [here](./docs/tex/document.pdf).

--- 
## Contributing to pySLAM

If you like pySLAM and would like to contribute to the code base, you can report bugs, leave comments and proposing new features through issues and pull requests on github. Feel free to get in touch at *luigifreda(at)gmail[dot]com*. Thank you!

---
## Roadmap

Many improvements and additional features are currently under development: 

- [x] Loop closing
- [x] Relocalization 
- [x] Stereo and RGBD support
- [x] Map saving/loading 
- [x] Modern DL matching algorithms 
- [x] Object detection
  - [x] Open vocabulary segment (object) detection
  - [ ] Object-level mapping [WIP] (Detic now allows to extract bounding boxes and segments of objects)
- [X] Semantic segmentation and mapping
  - [X] Dense closed-set labels
  - [X] Dense closed-set probability vectors
  - [X] Dense open vocabulary feature vectors
  - [X] New segmentation models (EOV-Seg, Detic, ODISE)
  - [X] Volumetric semantic mapping
- [x] 3D dense reconstruction 
- [x] Unified install procedure (single branch) for all OSs 
- [x] Trajectory saving 
- [x] Depth prediction integration, more models: VGGT, MoGE, etc. [WIP]
- [x] ROS1 and ROS2 support. Dedicated MCAP dataset.
- [x] Gaussian splatting integration
- [x] Documentation [WIP]
- [x] GTSAM integration [WIP]
- [ ] IMU integration
- [ ] LIDAR integration
- [x] Integration of direct methods in the tracker
- [x] XSt3r-based methods integration [WIP]
- [x] Evaluation scripts 
- [x] Additional camera models and native/rectified TUM-VI stereo (see [camera models](./cpp/modules/camera_models/README.md) and [TUM-VI](./docs/tum-vi.md))
- [ ] Integrate pypose library

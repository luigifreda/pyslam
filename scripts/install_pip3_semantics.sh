#!/usr/bin/env bash
# Author: Luigi Freda 
# This file is part of https://github.com/luigifreda/pyslam

SCRIPT_DIR_=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd ) # get script dir
SCRIPT_DIR_=$(readlink -f $SCRIPT_DIR_)  # this reads the actual path if a symbolic directory is used

ROOT_DIR="$SCRIPT_DIR_/.."

# ====================================================
# import the bash utils 
. "$ROOT_DIR"/bash_utils.sh 

cd "$ROOT_DIR" 

# ====================================================

#set -e

print_blue '================================================================'
print_blue "Installing python packages for semantics ..."

# Check if conda is installed
if command -v conda &> /dev/null; then
    CONDA_INSTALLED=true
else
    CONDA_INSTALLED=false
fi

# Check if pixi is activated
if [[ -n "$PIXI_PROJECT_NAME" ]]; then
    PIXI_ACTIVATED=true
else
    PIXI_ACTIVATED=false
fi


PYTHON_ENV=$(python3 -c "import sys; print(sys.prefix)")
echo "PYTHON_ENV: $PYTHON_ENV"

export WITH_PYTHON_INTERP_CHECK=ON  # in order to detect the correct python interpreter

# detect and configure CUDA 
. "$ROOT_DIR"/cuda_config.sh


# semantic mapping packages
# Torchvision will be installed already
# Install transformers with specific version due to API compatibility
# NOTE: pip calls here honor PIP_CONSTRAINT (numpy, torch, OpenCV), see scripts/pip_constraints.py
#pip install transformers==4.38.2 # originally suggested version 4.51.0
pip install "transformers>=4.41.2" # supports RTDetrV2 and rf_detr

# Install f3rm for the dense CLIP model. pyslam only uses f3rm.features.clip: install it with --no-deps plus
# the imports of that module, since f3rm depends on nerfstudio, which pins protobuf<=3.20.3, timm==0.6.7,
# opencv-python-headless==4.10.0.84 and (via nuscenes-devkit) numpy<2.
pip install "fpsample<0.3.0"  # required by f3rm without upgrading pybind11 version
pip install --no-deps f3rm
pip install ftfy regex einops gdown matplotlib tqdm torchtyping

pip install timm==1.0.31  # Depth Pro 2 (install_thirdparty.sh) needs timm>=1.0.27,<1.1 for its DINOv3 backbones

# Install Ultralytics for YOLO
pip install "ultralytics>=8.4.8"

print_blue '================================================================'
print_blue "Installing python packages for RF-DETR ..."
# Install RF-DETR
$SCRIPT_DIR_/install_rf_detr.sh

print_blue '================================================================'
print_blue "Installing python packages for detectron2 ..."
# Install detectron2
$SCRIPT_DIR_/install_detectron2.sh

print_blue '================================================================'
print_blue "Installing python packages for EOV-Seg ..."
# Install EOV-Seg
$SCRIPT_DIR_/install_eov_seg.sh

print_blue '================================================================'
print_blue "Installing python packages for Detic ..."
# Install Detic
$SCRIPT_DIR_/install_detic.sh

print_blue '================================================================'
print_blue "Installing python packages for ODISE ..."
# Install ODISE
$SCRIPT_DIR_/install_odise.sh


# for EOV-Seg
pip install open-clip-torch==2.24.0
# for depth-anything-3
pip install "einops>=0.7.0"
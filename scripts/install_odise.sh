#!/usr/bin/env bash
# Author: Luigi Freda 
# Author: Luigi Freda 
# This file is part of https://github.com/luigifreda/pyslam

#set -e

SCRIPT_DIR_=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd ) # get script dir
SCRIPT_DIR_=$(readlink -f $SCRIPT_DIR_)  # this reads the actual path if a symbolic directory is used

ROOT_DIR="$SCRIPT_DIR_/.."

# ====================================================
# import the bash utils 
. "$ROOT_DIR"/bash_utils.sh 

# ====================================================

# Setup environment for detectron2 installation
$SCRIPT_DIR_/install_detectron2.sh

cd $ROOT_DIR/thirdparty


if [ ! -d "odise" ]; then
    echo "Cloning ODISE..."
    git clone https://github.com/NVlabs/ODISE.git odise
    cd odise
    git apply ../odise.patch
    cd ..
fi

if [ -d "odise" ] && ! python3 -c "import odise, mask2former, ldm" 2>/dev/null; then
    # Install ODISE, Mask2Former and stable-diffusion-sdkit (which provides `ldm`) with --no-deps:
    # stable-diffusion-sdkit pins exact old versions (opencv-python==4.6.0.66, transformers==4.33.2,
    # omegaconf==2.1.1, einops==0.3.0, kornia==0.6, ...) that would downgrade shared packages and
    # overwrite the source-built cv2. ODISE runs fine with the versions already in the env
    # (see compatibility_patches.py). Remaining ODISE/Mask2Former deps are listed here without upper bounds,
    # so pip only adds what is missing (panopticapi and open-clip-torch come from install_eov_seg.sh).
    pip install "diffdist==0.1" "test-tube>=0.7.5" "boto3>=1.21.25" "hydra-core>=1.1.1" "nltk>=3.6.2" lvis
    pip install --no-deps "stable-diffusion-sdkit==2.1.5"
    pip install --no-build-isolation --no-deps ./odise/third_party/Mask2Former ./odise/
fi

# xformers is optional for ODISE (README: "Optional ... for efficient transformer").
# On macOS there are no prebuilt wheels; building from source fails with Apple clang (-fopenmp).
if [[ "$OSTYPE" == "darwin"* ]]; then
    print_yellow "Skipping xformers on macOS (optional for ODISE; not supported by Apple clang)"
elif ! python3 -c "import xformers" 2>/dev/null; then
    print_blue "Installing optional xformers for ODISE..."
    # Pin torch to the installed version: each xformers release requires an exact torch version, and an
    # unpinned install pulls the latest xformers, which replaces torch (and its CUDA libs) with a newer build.
    TORCH_BASE_VERSION=$(python3 -c "import torch; print(torch.__version__.split('+')[0])")
    pip install --no-build-isolation "xformers>=0.0.16" "torch==$TORCH_BASE_VERSION" || \
        print_yellow "xformers install failed (optional for ODISE; inference still works without it)"
fi

if [ -d "odise" ]; then
    # install back kornia target version since stable-diffusion-sdkit requires kornia=0.6.0 and downgrades it
    pip install --no-warn-conflicts --upgrade kornia==0.8.2
fi

cd $ROOT_DIR

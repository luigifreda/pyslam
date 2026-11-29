#!/usr/bin/env bash
# Author: Luigi Freda 
# This file is part of https://github.com/luigifreda/pyslam

#N.B: this install script allows you to run main_slam.py and all the scripts 

SCRIPT_DIR_=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd ) # get script dir
SCRIPT_DIR_=$(readlink -f $SCRIPT_DIR_)  # this reads the actual path if a symbolic directory is used

SCRIPTS_DIR="$SCRIPT_DIR_"
ROOT_DIR="$SCRIPT_DIR_/.."

# ====================================================
# import the utils 
. "$ROOT_DIR"/bash_utils.sh 

# ====================================================

STARTING_DIR=`pwd`
cd "$ROOT_DIR"

print_blue "Running install_all_pixi.sh"

#set -e

# clean the old .env file if it exists
if [ -f "$ROOT_DIR/.env" ]; then
  rm "$ROOT_DIR/.env"
fi
# drop the pip constraints of a previous install: they are regenerated once torch and OpenCV are installed
rm -f "$ROOT_DIR/constraints.txt"
unset PIP_CONSTRAINT

set_env_var "$ROOT_DIR/.env" USE_PIXI 1

# Check if pixi shell is active
if [[ -n "$PIXI_PROJECT_NAME" ]]; then
  echo "Inside pixi shell: $PIXI_PROJECT_NAME"
else
   print_red "ERROR: pixi shell is not active! Did you installe/activate pixi? Run: pixi shell" 
  exit 1 
fi


#pixi shell 
echo $(which python) 

# 1. install system packages 
$SCRIPTS_DIR/install_system_packages.sh    

# 2. Install workspace packages
pip install -e .

# 3. set up git submodules (we need to install gdown before this) 
$SCRIPTS_DIR/install_git_modules.sh 

# 4. configure the environment for pixi
PYTHON_EXECUTABLE=$(which python)
PYTHON_INCLUDE_DIR=$(python -c "from sysconfig import get_paths as gp; print(gp()['include'])")
PYTHON_LIBRARY=$(find $(dirname $PYTHON_EXECUTABLE)/.$SCRIPTS_DIR/lib -name libpython$(python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')").so | head -n 1)
echo PYTHON_EXECUTABLE: $PYTHON_EXECUTABLE
echo PYTHON_INCLUDE_DIR: $PYTHON_INCLUDE_DIR
echo PYTHON_LIBRARY: $PYTHON_LIBRARY

# This is needed to make pybind11 find the correct python interpreter within the pixi environment
export EXTERNAL_OPTIONS="-DPYTHON_EXECUTABLE=${PYTHON_EXECUTABLE} \
  -DPYTHON_INCLUDE_DIR=${PYTHON_INCLUDE_DIR} \
  -DPYTHON_LIBRARY=$PYTHON_LIBRARY"

export WITH_PYTHON_INTERP_CHECK=ON  # in order to detect the correct python interpreter 

# 5. install pip packages: some unresolved dep conflicts found in requirement-pip3.txt may be managed by the following command: 
. $SCRIPTS_DIR/install_pip3_packages.sh $EXTERNAL_OPTIONS

# 6. build and install thirdparty 
. $SCRIPTS_DIR/install_thirdparty.sh  $EXTERNAL_OPTIONS            # use . in order to inherit python env configuration and other environment vars 

# 7. build and install cpp stuff 
. $SCRIPTS_DIR/install_cpp.sh $EXTERNAL_OPTIONS                    # use . in order to inherit python env configuration and other environment vars 

# 8. install tools for semantics
# HACK: Moved the install of the semantic tools at the end of the install process to avoid some conflict issues among the deps
$SCRIPTS_DIR/install_pip3_semantics.sh    # must use "$SCRIPTS_DIR/"

# 9. outliers under macos
# NOTE: tensorflow 2.13 used to crash under mac and was replaced here by tensorflow 2.15 (see the troubleshooting document).
# pyslam now installs tensorflow 2.21, which supports numpy 2 (tensorflow 2.15 requires numpy<2), so no override is needed.

# 10. outliers 
pip install "pyarrow<19"  # See https://github.com/luigifreda/pyslam/issues/193
#pip install -U "protobuf>=5,<6" # For solving final issues with contextdesc
$SCRIPTS_DIR/install_protobuf.sh
# NOTE: There can be possible issues with delf and protobuf too. To solve them, run the following command:
#   cd <pyslam_root>/thirdparty/tensorflow_models/research/delf
#   protoc -I=. --python_out=. delf/protos/*.proto
pip install "wandb>=0.25.1,<0.26"
pip install "wandb>=0.25.1,<0.26" --force-reinstall --no-deps  # --no-deps: do not upgrade protobuf/setuptools/... behind our back
# Verify the detectron2 C++ extension against the installed torch stack and rebuild if needed.
$SCRIPTS_DIR/detectron_check.sh
# Restore the pins (numpy>=2, setuptools<81, typing_extensions, ...) that may have been overridden by previous steps
$SCRIPTS_DIR/install_final_pip_pins.sh

# Model weights of the thirdparty integrations are downloaded on first use.
# Set PYSLAM_PREFETCH_MODELS=1 to download all of them now (~43 GB), e.g. for offline machines.
if [ "${PYSLAM_PREFETCH_MODELS:-0}" = "1" ]; then
    python -m pyslam.visual_models legacy --all || print_yellow "Some model weights could not be prefetched"
fi

cd "$STARTING_DIR"
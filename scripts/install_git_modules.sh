#!/usr/bin/env bash
# Author: Luigi Freda 
# This file is part of https://github.com/luigifreda/pyslam

SCRIPT_DIR_=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd ) # get script dir
SCRIPT_DIR_=$(readlink -f $SCRIPT_DIR_)  # this reads the actual path if a symbolic directory is used

SCRIPTS_DIR="$SCRIPT_DIR_"
ROOT_DIR="$SCRIPT_DIR_/.."

# ====================================================
# import the bash utils 
. "$ROOT_DIR"/bash_utils.sh 

# ====================================================

#set -e
STARTING_DIR=`pwd`  
cd "$ROOT_DIR"  

print_blue '================================================'
print_blue "Checking and downloading git modules ..."
set_git_modules   



# NOTE: model weights (d2net, contextdesc, lfnet, geodesc, delf, ...) are downloaded on first use,
# see pyslam/visual_models/legacy_weights.json. Prefetch: python -m pyslam.visual_models legacy --all

# Patching d2net
print_blue '================================================'
print_blue "Patching d2net ..."
cd thirdparty/d2net
git apply ../d2net.patch 
cd "$ROOT_DIR"

# contextdesc is imported as a package
touch thirdparty/contextdesc/__init__.py


# Patching lfnet
print_blue '================================================'
print_blue "Patching lfnet ..."
cd thirdparty/lfnet 
git apply ../lfnet.patch 
touch __init__.py
cd "$ROOT_DIR"

# Updating keynet  
print_blue '================================================'
print_blue "Updating keynet ..."
cd thirdparty
# copy local changes 
#rsync ./keynet_changes/keynet_architecture.py ./keynet/keyNet/model/keynet_architecture.py
cd keynet
git apply ../keynet.patch 
cd "$ROOT_DIR"


# install delf
$SCRIPTS_DIR/install_delf.sh
cd "$ROOT_DIR"


# Updating vpr  
print_blue '================================================'
print_blue "Updating vpr ..."
cd thirdparty
cd vpr
git apply ../vpr.patch 
cd "$ROOT_DIR"


# Updating patch_netvlad  
print_blue '================================================'
print_blue "Updating patch_netvlad ..."
cd thirdparty
cd patch_netvlad
git apply ../patch_netvlad.patch 
cd "$ROOT_DIR"


# Patching lightglue
print_blue '================================================'
print_blue "Patching lightglue ..."
cd thirdparty
cd LightGlue
git apply ../lightglue.patch 
cd "$ROOT_DIR"


cd "$STARTING_DIR"
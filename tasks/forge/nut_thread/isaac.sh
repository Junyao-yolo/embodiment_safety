#!/usr/bin/env bash
set -e
source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate env_isaaclab
export OMNI_KIT_ACCEPT_EULA=YES
exec python -u "$@"

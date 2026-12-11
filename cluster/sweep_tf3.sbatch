#!/bin/bash
#SBATCH --job-name=pano_tf3
#SBATCH --account=grana_maxillo
#SBATCH --partition=all_usr_prod
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu_RTX_A5000_24G|gpu_RTX6000_24G|gpu_2080Ti_11G|gpu_2080_11G"
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=3:00:00
#SBATCH --output=/work/grana_maxillo/lborghi/code/cbct-panoramic/logs/sweep_tf3_%j.log

source /work/grana_maxillo/lborghi/env.sh
cd /work/grana_maxillo/lborghi/code/cbct-panoramic
PY=/work/grana_maxillo/lborghi/code/tf3-cbct-seg/.venv/bin/python
export PYTHONPATH=$PWD:$PWD/.deps
D=/work/grana_maxillo/lborghi/datasets
$PY -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'CUDA not available')" || exit 1
$PY cluster/sweep.py tf3 $D/ToothFairy3 $D/ToothFairy3_cbctseg out/tf3

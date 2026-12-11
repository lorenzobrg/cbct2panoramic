#!/bin/bash
#SBATCH --job-name=pano_e2e
#SBATCH --account=grana_maxillo
#SBATCH --partition=all_usr_prod
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu_RTX_A5000_24G|gpu_RTX6000_24G|gpu_2080Ti_11G|gpu_2080_11G"
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#SBATCH --output=/work/grana_maxillo/lborghi/code/cbct-panoramic/logs/e2e_%j.log

# End-to-end check on a CUDA GPU: tests, then segmentation + panoramic on the 50 ToothFairy3 test scans.
source /work/grana_maxillo/lborghi/env.sh
cd /work/grana_maxillo/lborghi/code/cbct-panoramic
PY=/work/grana_maxillo/lborghi/code/tf3-cbct-seg/.venv/bin/python
export PYTHONPATH=$PWD:$PWD/.deps
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY -c "import torch; print('cuda', torch.cuda.is_available())"
$PY -m pytest tests -q -p no:cacheprovider
$PY -m cbctpano.cli /work/grana_maxillo/lborghi/datasets/ToothFairy3/imagesTs out/e2e_test \
    --orientation raw --style all --overlay --geometry

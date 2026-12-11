#!/bin/bash
#SBATCH --job-name=pano_seg_tf3
#SBATCH --account=grana_maxillo
#SBATCH --partition=all_usr_prod
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu_RTX_A5000_24G|gpu_RTX6000_24G|gpu_2080Ti_11G|gpu_2080_11G"
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --output=/work/grana_maxillo/lborghi/code/cbct-panoramic/logs/seg_tf3_%j.log

source /work/grana_maxillo/lborghi/env.sh
cd /work/grana_maxillo/lborghi/code/tf3-cbct-seg
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python /work/grana_maxillo/lborghi/code/cbct-panoramic/cluster/seg_tf3.py \
    /work/grana_maxillo/lborghi/datasets/ToothFairy3 /work/grana_maxillo/lborghi/datasets/ToothFairy3_cbctseg

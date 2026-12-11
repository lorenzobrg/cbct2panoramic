#!/bin/bash
#SBATCH --job-name=pano_dicom
#SBATCH --account=grana_maxillo
#SBATCH --partition=all_usr_prod
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu_RTX_A5000_24G|gpu_RTX6000_24G|gpu_2080Ti_11G|gpu_2080_11G"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --output=/work/grana_maxillo/lborghi/code/cbct-panoramic/logs/sweep_dicom_%j.log

source /work/grana_maxillo/lborghi/env.sh
cd /work/grana_maxillo/lborghi/code/cbct-panoramic
PY=/work/grana_maxillo/lborghi/code/tf3-cbct-seg/.venv/bin/python
export PYTHONPATH=$PWD:$PWD/.deps
D=/work/grana_maxillo/lborghi/datasets
$PY -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'CUDA not available')" || exit 1
for n in R_0001 R_0010 F_023; do
  sub=Tr; [ -f $D/ToothFairy3/imagesTs/ToothFairy3${n}_0000.nii.gz ] && sub=Ts
  $PY cluster/hard_cases.py $D/ToothFairy3/images$sub/ToothFairy3${n}_0000.nii.gz $D/ToothFairy3_cbctseg/ToothFairy3$n.nii.gz out/hard_$n
done
$PY cluster/sweep.py dicom "${DICOM_DIR:?folder of clinical DICOM scans}" out/dicom

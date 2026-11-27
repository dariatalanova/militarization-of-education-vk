#!/bin/bash
# Склейка шардов полного прогона в один embeddings.npy + photos.csv, на CPU.
# Запуск (из корня репозитория): sbatch rag_tool/photo_search/slurm/merge_shards.sh
#SBATCH --job-name=merge_shards
#SBATCH --partition=regular
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/logs/merge_shards_%j.log

set -euo pipefail
DATA=${DATA:-/scratch/$USER}
SRC=${SRC:-$DATA/embeddings/metaclip2_h378_full}

module load Python/3.11.5-GCCcore-13.2.0
source ~/venvs/photo_search/bin/activate

python rag_tool/photo_search/index/merge_shards.py --src "$SRC"

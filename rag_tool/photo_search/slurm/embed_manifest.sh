#!/bin/bash
# Список всех фото финального датасета (manifest.csv) для полного прогона, на CPU.
# Запуск (из корня репозитория): sbatch rag_tool/photo_search/slurm/embed_manifest.sh
#SBATCH --job-name=embed_manifest
#SBATCH --partition=regular
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/logs/embed_manifest_%j.log

set -euo pipefail
DATA=${DATA:-/scratch/$USER}
OUT=${OUT:-$DATA/embeddings/metaclip2_h378_full}

module load Python/3.11.5-GCCcore-13.2.0
source ~/venvs/photo_search/bin/activate

python rag_tool/photo_search/embed_photos.py \
    --events "$DATA/final/events.csv.gz" \
    --photos "$DATA/photos/photos.csv" \
    --status "$DATA/photos/posts_status.csv" \
    --out "$OUT" --n 0 --manifest-only

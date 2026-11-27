#!/bin/bash
# Полный прогон эмбеддингов: все фото финального датасета, Slurm array из частей.
# Запуск (из корня репозитория):
#   M=$(sbatch --parsable rag_tool/photo_search/slurm/embed_manifest.sh)
#   sbatch --dependency=afterok:$M rag_tool/photo_search/slurm/embed_photos_full.sh
# Части независимы и докачиваются с места: упавшую/не успевшую часть I перезапустить
#   sbatch --array=I rag_tool/photo_search/slurm/embed_photos_full.sh
# PARTS должно совпадать с размером массива.
#SBATCH --job-name=embed_full
#SBATCH --partition=gpushort
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-11%6
#SBATCH --output=/scratch/%u/logs/embed_full_%A_%a.log

set -euo pipefail
DATA=${DATA:-/scratch/$USER}
OUT=${OUT:-$DATA/embeddings/metaclip2_h378_full}
PARTS=${PARTS:-12}

module load Python/3.11.5-GCCcore-13.2.0
source ~/venvs/photo_search/bin/activate
export HF_HOME=$DATA/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

python rag_tool/photo_search/embed_photos.py \
    --events "$DATA/final/events.csv.gz" \
    --photos "$DATA/photos/photos.csv" \
    --status "$DATA/photos/posts_status.csv" \
    --out "$OUT" --n 0 --workers 64 \
    --part "$SLURM_ARRAY_TASK_ID" --parts "$PARTS" "$@"

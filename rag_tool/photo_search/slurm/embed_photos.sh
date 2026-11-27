#!/bin/bash
# Эмбеддинги фото на GPU-узле кластера Hábrók.
# Запуск (из корня репозитория):  sbatch rag_tool/photo_search/slurm/embed_photos.sh [аргументы embed_photos.py]
# По умолчанию — пилот на 3000 фото. Повторный запуск продолжает с того же места.
#SBATCH --job-name=embed_photos
#SBATCH --partition=gpushort
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/logs/embed_photos_%j.log

set -euo pipefail
DATA=${DATA:-/scratch/$USER}
OUT=${OUT:-$DATA/embeddings/metaclip2_h378_pilot3000}

module load Python/3.11.5-GCCcore-13.2.0
source ~/venvs/photo_search/bin/activate
export HF_HOME=$DATA/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

python rag_tool/photo_search/embed_photos.py \
    --events "$DATA/final/events.csv.gz" \
    --photos "$DATA/photos/photos.csv" \
    --status "$DATA/photos/posts_status.csv" \
    --out "$OUT" --n 3000 "$@"

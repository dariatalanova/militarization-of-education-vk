#!/bin/bash
# Оценка CLIP «письмо с текстом» для всех фото постов про письма — по готовым векторам MetaCLIP 2, без GPU.
# Запуск (из корня репозитория): sbatch rag_tool/letters/slurm/clip_filter.sh
#SBATCH --job-name=letters_clip
#SBATCH --partition=regular
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/logs/letters_clip_%j.log

set -euo pipefail
DATA=${DATA:-/scratch/$USER}
OUT=${OUT:-$DATA/letters/clip}

module load Python/3.11.5-GCCcore-13.2.0
source ~/venvs/photo_search/bin/activate
export HF_HOME=$DATA/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

cd rag_tool/letters
python clip_filter.py --events "$DATA/final/events.csv.gz" --photos "$DATA/photos/photos.csv" \
    --emb "$DATA/embeddings/metaclip2_h378_full/merged" --out "$OUT"

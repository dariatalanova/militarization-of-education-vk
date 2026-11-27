#!/bin/bash
# Проверка эмбеддингов русскими запросами на GPU-узле Hábrók.
# Запуск (из корня репозитория):  sbatch rag_tool/photo_search/slurm/sanity_check.sh [аргументы sanity_check.py]
#SBATCH --job-name=sanity_check
#SBATCH --partition=gpushort
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/%u/logs/sanity_check_%j.log

set -euo pipefail
DATA=${DATA:-/scratch/$USER}
EMB=${EMB:-$DATA/embeddings/metaclip2_h378_pilot3000}
OUT=${OUT:-$DATA/photo_search/sanity_$(basename "$EMB")}

module load Python/3.11.5-GCCcore-13.2.0
source ~/venvs/photo_search/bin/activate
export HF_HOME=$DATA/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

python rag_tool/photo_search/search/sanity_check.py \
    --emb "$EMB" --queries rag_tool/photo_search/queries/sanity_queries.csv \
    --out "$OUT" "$@"

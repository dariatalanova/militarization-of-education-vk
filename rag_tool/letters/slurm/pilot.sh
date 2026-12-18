#!/bin/bash
# Пилот расшифровки писем: выборка 300 фото из постов про письма солдатам -> оценка CLIP -> расшифровка VLM.
# Перед первым запуском (на узле входа, где есть интернет) скачать VLM в кэш (~17 GB); MetaCLIP 2 там уже есть:
#   HF_HOME=/scratch/$USER/hf_cache python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-VL-8B-Instruct')"
# Нужны transformers >= 4.57 (Qwen3-VL). Запуск (из корня репозитория): sbatch rag_tool/letters/slurm/pilot.sh
# Каждый шаг пропускает готовое: после обрыва запустить так же ещё раз. Другая модель: sbatch --export=ALL,MODEL=...,TAG=... ...
#SBATCH --job-name=letters_pilot
#SBATCH --partition=gpushort
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/logs/letters_pilot_%j.log

set -euo pipefail
DATA=${DATA:-/scratch/$USER}
OUT=${OUT:-$DATA/letters/pilot}
MODEL=${MODEL:-Qwen/Qwen3-VL-8B-Instruct}
TAG=${TAG:-qwen3vl8b}

module load Python/3.11.5-GCCcore-13.2.0
source ~/venvs/photo_search/bin/activate
export HF_HOME=$DATA/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

cd rag_tool/letters
python sample.py --events "$DATA/final/events.csv.gz" --photos "$DATA/photos/photos.csv" --out "$OUT" --n 300
python clip_score.py --sample "$OUT/sample.csv" --out "$OUT/clip_scores.csv"
python transcribe.py --sample "$OUT/sample.csv" --out "$OUT/transcripts_$TAG.jsonl" --model "$MODEL"

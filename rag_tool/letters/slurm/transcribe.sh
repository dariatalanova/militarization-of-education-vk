#!/bin/bash
# Расшифровка VLM для готовой выборки (sample.csv): только шаг transcribe.py, без выборки и CLIP.
# Пилот на фото с оценкой CLIP >= 0.076 (выборку сделать заранее на узле входа):
#   python rag_tool/letters/sample.py --clip /scratch/$USER/letters/clip/clip_scores.csv.gz --min-score 0.076 \
#       --out /scratch/$USER/letters/pilot_clip --n 60
#   sbatch --gpus-per-node=a100:1 rag_tool/letters/slurm/transcribe.sh
# Другая папка, модель или штраф за повторы: sbatch --export=ALL,DIR=...,MODEL=...,TAG=...,PENALTY=... ...
# (на Hábrók SBATCH_EXPORT=NONE: переменные перед sbatch в задачу не попадают); повторный запуск пропускает готовые фото.
# GPU лучше без V100: у неё нет bf16, и время на фото не показательно.
#SBATCH --job-name=letters_vlm
#SBATCH --partition=gpushort
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/logs/letters_vlm_%j.log

set -euo pipefail
DATA=${DATA:-/scratch/$USER}
DIR=${DIR:-$DATA/letters/pilot_clip}
MODEL=${MODEL:-Qwen/Qwen3-VL-8B-Instruct}
TAG=${TAG:-qwen3vl8b}

module load Python/3.11.5-GCCcore-13.2.0
source ~/venvs/photo_search/bin/activate
export HF_HOME=$DATA/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd rag_tool/letters
python transcribe.py --sample "$DIR/sample.csv" --out "$DIR/transcripts_$TAG.jsonl" --model "$MODEL" \
    --repetition-penalty "${PENALTY:-1.05}"

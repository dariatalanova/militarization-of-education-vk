#!/bin/bash
# Чистка расшифровок от повторов (clean.py), жанр текста (письмо / сочинение / другое) и эмоции только в письмах
# (emotions.py) для готовой папки с расшифровками.
# Один раз на узле входа: скачать LLM (~65 GB, та же, что для эмоций в постах) и поставить пакеты:
#   HF_HOME=/scratch/$USER/hf_cache hf download Qwen/Qwen2.5-32B-Instruct
#   source ~/venvs/photo_search/bin/activate && pip install bitsandbytes pymorphy3
# Запуск: sbatch --export=ALL,DIR=/scratch/$USER/letters/top_1k,TAG=qwen3vl8b_rp105 rag_tool/letters/slurm/emotions.sh
# Проверенные фрагменты (verify.py) вместо расшифровок, эмоции дописываются в verified_TAG.csv (clean.py не нужен):
#   sbatch --export=ALL,DIR=/scratch/$USER/letters/top_500,TAG=qwen3vl32b_frag,SOURCE=verified rag_tool/letters/slurm/emotions.sh
# Без скачивания — та же VLM, что расшифровывала, как текстовая модель:
#   sbatch --export=ALL,DIR=...,TAG=...,MODEL=Qwen/Qwen3-VL-8B-Instruct,BITS=16 rag_tool/letters/slurm/emotions.sh
# (на Hábrók SBATCH_EXPORT=NONE: переменные перед sbatch в задачу не попадают)
#SBATCH --job-name=letters_emotions
#SBATCH --partition=gpushort
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/logs/letters_emotions_%j.log

set -euo pipefail
DATA=${DATA:-/scratch/$USER}
DIR=${DIR:-$DATA/letters/top_1k}
TAG=${TAG:-qwen3vl8b_rp105}
MODEL=${MODEL:-Qwen/Qwen2.5-32B-Instruct}
BITS=${BITS:-4}
SOURCE=${SOURCE:-letters}

module load Python/3.11.5-GCCcore-13.2.0
source ~/venvs/photo_search/bin/activate
export HF_HOME=$DATA/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd rag_tool/letters
if [ "$SOURCE" = letters ]; then python clean.py --dir "$DIR" --tag "$TAG"; fi
python emotions.py --dir "$DIR" --tag "$TAG" --model "$MODEL" --bits "$BITS" --source "$SOURCE"

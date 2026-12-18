#!/bin/bash
# Фрагменты писем без выдумок: три прочтения каждого фото в режиме --prompt fragments (всё фото, верхняя и нижняя
# половины, увеличенные до 1600 px), затем verify.py оставляет куски, совпавшие в прочтении целиком и по половинам.
# Каждая порция (CHUNK фото) проходит все три прочтения сразу, так что verify.py можно запускать по ходу работы.
#   sbatch --export=ALL,DIR=/scratch/$USER/letters/top_1k,MODEL=Qwen/Qwen3-VL-32B-Instruct,TAG=qwen3vl32b_frag \
#       rag_tool/letters/slurm/fragments.sh
# 32B в bf16 (~66 ГБ) не помещается на A100 40 ГБ: по умолчанию RTX Pro 6000 (96 ГБ) или --gpus-per-node=a100:2;
# для 8B хватит --gpus-per-node=a100:1 --mem=32G.
# (на Hábrók SBATCH_EXPORT=NONE: переменные перед sbatch в задачу не попадают); повторный запуск пропускает готовые фото.
#SBATCH --job-name=letters_frag
#SBATCH --partition=gpumedium
#SBATCH --gpus-per-node=rtx_pro_6000:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/%u/logs/letters_frag_%j.log

set -euo pipefail
DATA=${DATA:-/scratch/$USER}
DIR=${DIR:-$DATA/letters/fragments_test}
MODEL=${MODEL:-Qwen/Qwen3-VL-8B-Instruct}
TAG=${TAG:-qwen3vl8b_frag}

module load Python/3.11.5-GCCcore-13.2.0
# torch cu128: RTX Pro 6000 (Blackwell, sm_120) не работает со сборкой cu124 из photo_search
source ~/venvs/${VENV:-photo_search_cu128}/bin/activate
export HF_HOME=$DATA/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd rag_tool/letters
python transcribe.py --sample "$DIR/sample.csv" --out "$DIR/transcripts_${TAG}_{view}.jsonl" --model "$MODEL" \
    --prompt fragments --view full,top,bottom --upscale --chunk "${CHUNK:-16}" --repetition-penalty "${PENALTY:-1.05}"
python verify.py --dir "$DIR" --tag "$TAG"

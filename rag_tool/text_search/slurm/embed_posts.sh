#!/bin/bash
# Эмбеддинги текстов всех постов-событий (bge-m3) на GPU, затем склейка шардов в merged/.
# Перед первым запуском (на узле входа, где есть интернет) скачать модель в кэш:
#   HF_HOME=/scratch/$USER/hf_cache python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3', allow_patterns=['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','sentencepiece.bpe.model','pytorch_model.bin'])"
# Запуск (из корня репозитория): sbatch rag_tool/text_search/slurm/embed_posts.sh
# Не успела за отведённое время — запустить так же ещё раз: готовые шарды пропускаются.
#SBATCH --job-name=embed_posts
#SBATCH --partition=gpushort
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/logs/embed_posts_%j.log

set -euo pipefail
DATA=${DATA:-/scratch/$USER}
OUT=${OUT:-$DATA/embeddings/bge_m3_posts}

module load Python/3.11.5-GCCcore-13.2.0
source ~/venvs/photo_search/bin/activate
export HF_HOME=$DATA/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=true

python rag_tool/text_search/embed_posts.py embed --events "$DATA/final/events.csv.gz" --out "$OUT" "$@"
python rag_tool/text_search/embed_posts.py merge --out "$OUT"

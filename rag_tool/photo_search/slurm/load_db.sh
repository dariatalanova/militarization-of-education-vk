#!/bin/bash
# Загрузка в PostgreSQL: итоговый датасет (events, event_publics), затем эмбеддинги фото (photos), на CPU.
# Индексы строятся отдельно, на самом сервере БД: scripts/database/photos_index.sql (через nohup psql)
# Запуск (из корня репозитория): sbatch rag_tool/photo_search/slurm/load_db.sh
# Повторный запуск: load_final.py остановится, если events уже не пуста (тогда STEPS=photos), load продолжит photos.
#SBATCH --job-name=load_db
#SBATCH --partition=regular
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/logs/load_db_%j.log

set -euo pipefail
DATA=${DATA:-/scratch/$USER}
MERGED=${MERGED:-$DATA/embeddings/metaclip2_h378_full/merged}
STEPS=${STEPS:-"final photos"}

module load Python/3.11.5-GCCcore-13.2.0
source ~/venvs/photo_search/bin/activate

python scripts/database/db.py
if [[ " $STEPS " == *" final "* ]]; then
    python -u scripts/database/load_final.py --events "$DATA/final/events.csv.gz" --publics "$DATA/final/publics.csv"
fi
if [[ " $STEPS " == *" photos "* ]]; then
    python -u scripts/database/load_embeddings.py load --emb "$MERGED/embeddings.npy" --photos "$MERGED/photos.csv"
fi
python scripts/database/db.py

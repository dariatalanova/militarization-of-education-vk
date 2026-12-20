#!/bin/bash
# Загрузка эмбеддингов постов (merged/ после embed_posts.sh) в таблицу post_embeddings, на CPU.
# Роль с правом записи пускают только с самого сервера БД, поэтому задача открывает SSH-туннель:
# ключ ~/.ssh/id_db_tunnel, пользователь pgtunnel на сервере может только пробросить порт 5432 (без shell).
# Хост сервера — DB_SERVER (переменная окружения или .env; если его нет — DB_HOST из .env), пароль роли — DB_* в .env.
# Запуск (из корня репозитория): sbatch rag_tool/text_search/slurm/load_db.sh
# После обрыва — запустить ещё раз: загрузка продолжится с уже загруженных строк.
# Индекс HNSW строится потом на самом сервере: database/post_embeddings_index.sql.
#SBATCH --job-name=load_post_emb
#SBATCH --partition=regular
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/logs/load_post_emb_%j.log

set -euo pipefail
DATA=${DATA:-/scratch/$USER}
MERGED=${MERGED:-$DATA/embeddings/bge_m3_posts/merged}
DB_SERVER=${DB_SERVER:-$(grep -E '^DB_SERVER=' .env | cut -d= -f2- || true)}
DB_SERVER=${DB_SERVER:-$(grep -E '^DB_HOST=' .env | cut -d= -f2-)}
PORT=${PORT:-15432}

module load Python/3.11.5-GCCcore-13.2.0
source ~/venvs/photo_search/bin/activate

# туннель: localhost:$PORT на этом узле -> localhost:5432 на сервере БД; закрывается при выходе из задачи
ssh -i ~/.ssh/id_db_tunnel -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o StrictHostKeyChecking=accept-new \
    -N -L "$PORT:localhost:5432" "pgtunnel@$DB_SERVER" &
TUNNEL=$!
trap 'kill $TUNNEL 2>/dev/null' EXIT
sleep 5

export DB_HOST=localhost DB_PORT=$PORT DB_SSLMODE=prefer
python database/db.py
python -u database/load_post_embeddings.py --emb "$MERGED/embeddings.npy" --ids "$MERGED/ids.csv"

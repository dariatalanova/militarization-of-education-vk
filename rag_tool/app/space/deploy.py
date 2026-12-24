"""Выкладка интерфейса в публичный Hugging Face Space (Docker, CPU Upgrade, сон через час без посетителей).

Space публичный с 2026-12-07 (решение автора): лица размываются (faces.py), детектор пропускает ~1%; ссылок на посты
в интерфейсе нет. Будить Space может любой посетитель, поэтому таймер сна обязателен. Нужен вход в HF (`.venv/bin/hf auth login`) и кредиты на счёте (платное железо).

    .venv/bin/python rag_tool/app/space/deploy.py push      # создать Space (если нет), секреты, код, модель
    .venv/bin/python rag_tool/app/space/deploy.py status    # стадия, железо, таймер сна
    .venv/bin/python rag_tool/app/space/deploy.py pause     # остановить (не тарифицируется до ручного запуска)
    .venv/bin/python rag_tool/app/space/deploy.py restart

Секреты Space берутся из .env и не печатаются: база — роль только для чтения APP_DB_* и только по SSL.
Веса модели запросов (2,5 GB) в Space не помещаются (лимит репозитория Space 1 GB): они лежат в репозитории
моделей MODEL_REPO и скачиваются при сборке образа; если он приватный, в Space нужен секрет HF_TOKEN
(токен только на чтение, добавляется вручную в настройках Space).
"""
import argparse
import os
from pathlib import Path

from dotenv import dotenv_values
from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
REPO = os.environ.get('SPACE_REPO', 'daritalan/vk-schools')
HARDWARE = 'cpu-upgrade'
SLEEP = 3600  # секунд без посетителей до сна; во сне Space не тарифицируется
MODEL_REPO = 'daritalan/metaclip2-h378-text'  # веса модели запросов (text_encoder.py export)

# путь в Space -> путь в проекте; структура папок та же, что в репозитории, поэтому импорты не меняются
FILES = {
    'README.md': HERE / 'card.md',
    'Dockerfile': HERE / 'Dockerfile',
    'requirements.txt': HERE / 'requirements.txt',
    'rag_tool/app/space/start.sh': HERE / 'start.sh',
    'rag_tool/app/space/serve.py': HERE / 'serve.py',
    'rag_tool/photo_search/queries/sanity_queries.csv': ROOT / 'rag_tool/photo_search/queries/sanity_queries.csv',
    'rag_tool/photo_search/queries/null_queries.csv': ROOT / 'rag_tool/photo_search/queries/null_queries.csv',
    **{f'rag_tool/app/{n}': ROOT / 'rag_tool/app' / n
       for n in ['app.py', 'common.py', 'faces.py', 'i18n.py', 'tool_view.py', 'search_view.py', 'posts_view.py',
                 'dashboard_view.py', 'map/regions.geojson', 'map/minors.csv',
                 'models/face_detection_yunet_2023mar.onnx']},
    **{f'rag_tool/photo_search/search/{n}': ROOT / 'rag_tool/photo_search/search' / n
       for n in ['search.py', 'text_encoder.py', 'rewrite.py', 'rewrite_benchmark.py', 'similarity_profile.py']},
    'database/db.py': ROOT / 'database/db.py',
    **{f'rag_tool/{n}': ROOT / 'rag_tool' / n
       for n in ['llm.py', 'router.py', 'answer.py', 'sql/llm_sql.py', 'sql/templates.py', 'text_search/retrieve.py', 'text_search/encoder.py']},
}


def Secrets():
    env = dotenv_values(ROOT / '.env')
    missing = [k for k in ('DB_HOST', 'DB_NAME', 'APP_DB_USER', 'APP_DB_PASSWORD') if not env.get(k)]
    if missing:
        raise SystemExit(f'В .env нет {", ".join(missing)}')
    if env['DB_HOST'] in ('localhost', '127.0.0.1'):
        raise SystemExit('DB_HOST в .env — localhost (туннель); для Space нужен внешний адрес сервера')
    secrets = {'DB_HOST': env['DB_HOST'], 'DB_PORT': env.get('DB_PORT') or '5432', 'DB_NAME': env['DB_NAME'],
               'DB_USER': env['APP_DB_USER'], 'DB_PASSWORD': env['APP_DB_PASSWORD'], 'DB_SSLMODE': 'require'}
    # языковая модель через API (rag_tool/llm.py): ключ — только секретом Space
    for key in ('LLM_API_KEY', 'LLM_API_MODEL', 'LLM_API_URL'):
        if env.get(key):
            secrets[key] = env[key]
    return secrets


def CheckSleep(api):
    # публичный Space может разбудить любой посетитель: без таймера сна платное железо работало бы постоянно
    if api.get_space_runtime(REPO).sleep_time != SLEEP:
        api.set_space_sleep_time(REPO, SLEEP)
        print(f'Таймер сна восстановлен: {SLEEP // 60} мин')


def Push(api):
    if not api.repo_exists(REPO, repo_type='space'):
        api.create_repo(REPO, repo_type='space', space_sdk='docker', private=False,
                        space_hardware=HARDWARE, space_sleep_time=SLEEP)
        print(f'Создан публичный Space {REPO}: {HARDWARE}, сон через {SLEEP // 60} мин')
    CheckSleep(api)
    for key, value in Secrets().items():
        api.add_space_secret(REPO, key, value)
    print('Секреты базы обновлены (роль только для чтения, SSL)')

    # веса модели в Space не кладутся (лимит 1 GB): Dockerfile скачивает их из MODEL_REPO при сборке
    operations = [CommitOperationAdd(path, str(src)) for path, src in FILES.items()]
    api.create_commit(REPO, operations, repo_type='space', commit_message='Update interface')
    print(f'Код выложен, Space пересобирается: https://huggingface.co/spaces/{REPO}')


def Status(api):
    rt = api.get_space_runtime(REPO)
    print(f'{REPO}: stage={rt.stage}, hardware={rt.hardware} (requested {rt.requested_hardware}), '
          f'sleep={rt.sleep_time} s, private={api.space_info(REPO).private}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['push', 'status', 'pause', 'restart'])
    args = parser.parse_args()
    api = HfApi()
    if args.command == 'push':
        Push(api)
    elif args.command == 'pause':
        api.pause_space(REPO)
    elif args.command == 'restart':
        CheckSleep(api)
        api.restart_space(REPO)
    Status(api)

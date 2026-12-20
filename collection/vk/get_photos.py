"""
Фото из постов про мероприятия (финальные данные — data/events/topics/llm_topics_*.csv).

Два шага, оба можно прерывать и перезапускать — продолжат с места остановки:

  python3 get_photos.py links      # ссылки на фото через VK API (wall.getById)
  python3 get_photos.py download   # скачивание фото по собранным ссылкам

Результат в data/photos/:
  photos.csv         — одна строка = одна фотография:
                       owner_id, post_id, photo_n, photo_id, from_repost,
                       width, height, url (самый большой размер), url_604, file
  posts_status.csv   — по строке на пост: ok / not_found (пост удалён), n_photos
  images/<id паблика без минуса>/<post_id>_<photo_n>.jpg — сами фото
  download_errors.log

Опции download:
  --size max|604   какой размер качать (max ~ до 2560px, 604 ~ в 5-10 раз меньше)
  --dest PATH      куда класть фото (например, внешний диск), по умолчанию data/photos/images
  --limit N        скачать только первые N фото (проверка)
"""
import argparse
import concurrent.futures
import csv
import glob
import os
import queue
import threading
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / '.env')

TOKENS = {k: v for k, v in sorted(os.environ.items()) if k.startswith('TOKEN_') and v}
VK_API_VERSION = '5.131'
API_URL = 'https://api.vk.com/method/wall.getById'

TOPICS_GLOB = str(PROJECT_ROOT / 'data' / 'events' / 'topics' / 'llm_topics_*.csv')
PHOTOS_DIR = PROJECT_ROOT / 'data' / 'photos'
PHOTOS_FILE = PHOTOS_DIR / 'photos.csv'
STATUS_FILE = PHOTOS_DIR / 'posts_status.csv'
IMAGES_DIR = PHOTOS_DIR / 'images'
ERRORS_FILE = PHOTOS_DIR / 'download_errors.log'

PHOTO_COLUMNS = ['owner_id', 'post_id', 'photo_n', 'photo_id', 'from_repost',
                 'width', 'height', 'url', 'url_604', 'file']
STATUS_COLUMNS = ['owner_id', 'post_id', 'status', 'n_photos']

INCLUDE_REPOST_PHOTOS = True
BATCH_SIZE = 100                 # предел wall.getById
RETRY_LIMIT = 3
THROTTLE = 0.34                  # пауза между запросами на каждый токен
RATE_LIMIT_CODES = {6, 9, 29}
DEAD_TOKEN_CODES = {5, 8, 17}

DOWNLOAD_THREADS = 16
DOWNLOAD_TIMEOUT = 30

write_lock = threading.Lock()
csv.field_size_limit(10 ** 9)


# ---------- шаг 1: ссылки ----------

def load_event_posts():
    """Уникальные (owner_id, post_id) из всех файлов topics."""
    files = sorted(glob.glob(TOPICS_GLOB))
    if not files:
        raise SystemExit(f'Нет файлов {TOPICS_GLOB} — распакуйте topics из архивов в data/events/')
    posts = {}
    for path in tqdm(files, desc='Читаем topics'):
        with open(path, encoding='utf-8', newline='') as f:
            for row in csv.DictReader(f):
                try:
                    key = (int(float(row['owner_id'])), int(float(row['post_id'])))
                except (KeyError, ValueError):
                    continue
                posts[key] = None
    return list(posts)


def load_done_posts():
    if not STATUS_FILE.exists():
        return set()
    with open(STATUS_FILE, encoding='utf-8', newline='') as f:
        return {(int(r['owner_id']), int(r['post_id'])) for r in csv.DictReader(f)}


def open_csv_append(path, columns):
    is_new = not path.exists() or path.stat().st_size == 0
    f = open(path, 'a', encoding='utf-8', newline='')
    writer = csv.DictWriter(f, fieldnames=columns)
    if is_new:
        writer.writeheader()
    return f, writer


class DeadToken(Exception):
    pass


def get_posts_by_id(pairs, token):
    """pairs — список (owner_id, post_id). Возвращает список постов или None."""
    params = {
        'posts': ','.join(f'{o}_{p}' for o, p in pairs),
        'extended': 0,
        'access_token': token,
        'v': VK_API_VERSION,
    }
    for attempt in range(1, RETRY_LIMIT + 1):
        try:
            data = requests.post(API_URL, data=params, timeout=15).json()
        except Exception as e:
            print(f'wall.getById: {e} (попытка {attempt})')
            time.sleep(2 ** attempt)
            continue
        if 'error' in data:
            code = data['error'].get('error_code')
            if code in RATE_LIMIT_CODES:
                time.sleep(2 ** attempt * 5)
                continue
            if code in DEAD_TOKEN_CODES:
                raise DeadToken(data['error'].get('error_msg', ''))
            print(f"wall.getById: ошибка API {code} — {data['error'].get('error_msg', '')}")
            return None
        resp = data.get('response')
        if resp is None:
            return None
        return resp if isinstance(resp, list) else resp.get('items', [])
    return None


def photo_sizes(photo):
    """(самый большой размер, размер 604px) одной фотографии."""
    sizes = [s for s in photo.get('sizes', []) if s.get('url')]
    orig = photo.get('orig_photo')
    if orig and orig.get('url'):
        sizes.append(orig)
    if not sizes:
        return None, None
    biggest = max(sizes, key=lambda s: (s.get('width') or 0) * (s.get('height') or 0))
    small = next((s for s in sizes if s.get('type') == 'x'), biggest)
    return biggest, small


def extract_photos(post):
    """[(photo, from_repost), ...] — фото поста и, при необходимости, репоста."""
    found = [(a['photo'], False) for a in post.get('attachments') or [] if a.get('type') == 'photo']
    if INCLUDE_REPOST_PHOTOS:
        for repost in post.get('copy_history') or []:
            found += [(a['photo'], True) for a in repost.get('attachments') or []
                      if a.get('type') == 'photo']
    return found


def image_path(owner_id, post_id, photo_n):
    """Путь к фото относительно папки images."""
    return f'{abs(owner_id)}/{post_id}_{photo_n}.jpg'


def collect_links(batches, token_name, writers, progress):
    """Берёт пачки из общей очереди; если токен умер — возвращает пачку в очередь."""
    photos_writer, status_writer, files = writers
    token = TOKENS[token_name]
    while True:
        try:
            batch = batches.get_nowait()
        except queue.Empty:
            return
        try:
            posts = get_posts_by_id(batch, token)
        except DeadToken as e:
            batches.put(batch)
            print(f'{token_name} не работает ({e}) — его работу заберут остальные токены')
            return
        time.sleep(THROTTLE)
        if posts is None:          # не отмечаем — попадёт в следующий запуск
            progress.update(len(batch))
            continue

        by_key = {(p.get('owner_id'), p.get('id')): p for p in posts}
        photo_rows, status_rows = [], []
        for owner_id, post_id in batch:
            post = by_key.get((owner_id, post_id))
            if post is None:
                status_rows.append(dict(owner_id=owner_id, post_id=post_id,
                                        status='not_found', n_photos=0))
                continue
            n = 0
            for photo, from_repost in extract_photos(post):
                biggest, small = photo_sizes(photo)
                if not biggest:
                    continue
                n += 1
                photo_rows.append(dict(
                    owner_id=owner_id, post_id=post_id, photo_n=n,
                    photo_id=f"{photo.get('owner_id')}_{photo.get('id')}",
                    from_repost=int(from_repost),
                    width=biggest.get('width'), height=biggest.get('height'),
                    url=biggest['url'], url_604=small['url'],
                    file=image_path(owner_id, post_id, n),
                ))
            status_rows.append(dict(owner_id=owner_id, post_id=post_id,
                                    status='ok', n_photos=n))

        with write_lock:   # сначала фото, потом статус — чтобы при обрыве пост перезапросился
            photos_writer.writerows(photo_rows)
            status_writer.writerows(status_rows)
            for f in files:
                f.flush()
        progress.update(len(batch))


def live_tokens(sample_post):
    """Имена токенов, которые отвечают (заблокированные отбрасываем сразу)."""
    alive = []
    for name, token in TOKENS.items():
        try:
            get_posts_by_id([sample_post], token)
            alive.append(name)
        except DeadToken as e:
            print(f'{name} не работает ({e}) — пропускаем')
        time.sleep(THROTTLE)
    return alive


def run_links():
    if not TOKENS:
        raise SystemExit('В .env нет TOKEN_*')
    PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
    all_posts = load_event_posts()
    done = load_done_posts()
    left = [p for p in all_posts if p not in done]
    print(f'Постов про мероприятия: {len(all_posts)}, уже обработано: {len(done)}, осталось: {len(left)}')
    if not left:
        return

    if done:   # убираем фото постов, по которым не успел записаться статус
        drop_unfinished_photos(done)

    tokens = live_tokens(left[0])
    if not tokens:
        raise SystemExit('Ни один токен не работает')
    print(f'Рабочие токены: {", ".join(tokens)}')

    batches = queue.Queue()
    for i in range(0, len(left), BATCH_SIZE):
        batches.put(left[i:i + BATCH_SIZE])

    pf, pw = open_csv_append(PHOTOS_FILE, PHOTO_COLUMNS)
    sf, sw = open_csv_append(STATUS_FILE, STATUS_COLUMNS)
    try:
        with tqdm(total=len(left), desc='Ссылки на фото') as progress:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(tokens)) as ex:
                futures = [ex.submit(collect_links, batches, name, (pw, sw, (pf, sf)), progress)
                           for name in tokens]
                for fut in futures:
                    fut.result()
    finally:
        pf.close()
        sf.close()
    if not batches.empty():
        print(f'Не хватило живых токенов: осталось {batches.qsize()} пачек — перезапустите позже')
    print(f'Готово: {PHOTOS_FILE}')


def drop_unfinished_photos(done):
    if not PHOTOS_FILE.exists():
        return
    tmp = PHOTOS_FILE.with_suffix('.tmp')
    with open(PHOTOS_FILE, encoding='utf-8', newline='') as fin, \
            open(tmp, 'w', encoding='utf-8', newline='') as fout:
        w = csv.DictWriter(fout, fieldnames=PHOTO_COLUMNS)
        w.writeheader()
        w.writerows(r for r in csv.DictReader(fin)
                    if (int(r['owner_id']), int(r['post_id'])) in done)
    tmp.replace(PHOTOS_FILE)


# ---------- шаг 2: скачивание ----------

thread_local = threading.local()


def session():
    if not hasattr(thread_local, 's'):
        thread_local.s = requests.Session()
    return thread_local.s


def download_one(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        return 'skip'
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, RETRY_LIMIT + 1):
        try:
            r = session().get(url, timeout=DOWNLOAD_TIMEOUT)
            if r.status_code == 200 and r.content:
                part = dest.with_suffix('.part')
                part.write_bytes(r.content)
                part.replace(dest)
                return 'ok'
            if r.status_code in (403, 404, 410):
                return f'http {r.status_code}'
        except requests.RequestException:
            pass
        time.sleep(2 ** attempt)
    return 'failed'


def run_download(size, dest, limit):
    if not PHOTOS_FILE.exists():
        raise SystemExit('Сначала соберите ссылки: python3 get_photos.py links')
    url_col = 'url' if size == 'max' else 'url_604'
    with open(PHOTOS_FILE, encoding='utf-8', newline='') as f:
        jobs = [(r[url_col], dest / r['file']) for r in csv.DictReader(f)]
    if limit:
        jobs = jobs[:limit]
    print(f'Фото: {len(jobs)}, размер: {size}, папка: {dest}')

    stats = {}
    with open(ERRORS_FILE, 'a', encoding='utf-8') as log, \
            tqdm(total=len(jobs), desc='Скачивание') as progress, \
            concurrent.futures.ThreadPoolExecutor(max_workers=DOWNLOAD_THREADS) as ex:
        for start in range(0, len(jobs), 5000):     # порциями, чтобы не держать миллионы futures
            chunk = jobs[start:start + 5000]
            for (url, path), result in zip(chunk, ex.map(lambda j: download_one(*j), chunk)):
                stats[result] = stats.get(result, 0) + 1
                if result not in ('ok', 'skip'):
                    log.write(f'{result}\t{path}\t{url}\n')
                progress.update(1)
    print('Итог:', stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('step', choices=['links', 'download'])
    parser.add_argument('--size', choices=['max', '604'], default='max')
    parser.add_argument('--dest', type=Path, default=IMAGES_DIR)
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args()
    if args.step == 'links':
        run_links()
    else:
        run_download(args.size, args.dest, args.limit)


if __name__ == '__main__':
    main()

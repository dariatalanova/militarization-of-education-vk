import os
import json
import time
import logging
import threading
import concurrent.futures
from datetime import datetime, timedelta
import requests
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

TOKENS = [v for k, v in os.environ.items() if k.startswith('TOKEN_')]
VK_API_VERSION = "5.103"
API_URL = 'https://api.vk.com/method/wall.get'

OUTPUT_FILE = '../../data/vk/posts/posts16.jsonl'
IDS_DONE_FILE = '../../data/vk/posts/ids_done.txt'
GROUPS_FILE = '../../data/reference/id_groups.csv'

CUTOFF_DATE = datetime(2026, 2, 20)
ACTIVE_WITHIN_DAYS = 30

RETRY_LIMIT = 3
REQUEST_TIMEOUT = 10
THROTTLE = 0.34
SLEEP_ON_RATE_LIMIT = 30

RATE_LIMIT_CODES = {6, 9}

write_lock = threading.Lock()

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s][%(threadName)s] %(message)s',
    datefmt='%H:%M:%S',
)
log = logging.getLogger(__name__)


class RateLimitError(Exception):
    """VK вернул ошибку лимита запросов — нужно подождать и повторить"""


def CetGroups():
    df = pd.read_csv(GROUPS_FILE)
    print(len(df['owner_id'].to_list()))
    return df['owner_id'].to_list()


def Request(session, params):
    response = session.get(API_URL, params=params, timeout=REQUEST_TIMEOUT)
    data = response.json()

    if 'error' in data:
        code = data['error'].get('error_code')
        if code in RATE_LIMIT_CODES:
            raise RateLimitError(data['error'].get('error_msg', ''))
        return None, None

    resp = data['response']
    return resp['count'], resp['items']


def GetPosts(session, owner_id, offset, token):
    params = {
        "owner_id": owner_id,
        "count": 100,
        "offset": offset,
        "access_token": token,
        "v": VK_API_VERSION,
    }
    for attempt in range(1, RETRY_LIMIT + 1):
        try:
            result = Request(session, params)
            time.sleep(THROTTLE)
            return result
        except RateLimitError:
            time.sleep(SLEEP_ON_RATE_LIMIT)
        except requests.RequestException as e:
            if attempt < RETRY_LIMIT:
                time.sleep(THROTTLE)
            else:
                log.warning(f"owner={owner_id} offset={offset}: {e}")
                return None, None
    return None, None


def CheckDates(data):
    if data and len(data) > 1:
        post_date = datetime.fromtimestamp(data[1]['date'])
        active_after = datetime.now() - timedelta(days=ACTIVE_WITHIN_DAYS)
        return post_date > active_after
    return False


def WriteToFile(data, owner_id):
    if not data:
        return 0

    lines = []
    for item in data:
        item_date = datetime.fromtimestamp(item['date'])
        if item_date > CUTOFF_DATE:
            lines.append(json.dumps({
                'OwnerID': -abs(owner_id),
                'PostText': item.get('text', None),
                'PostID': item['id'],
                'PostDate': item_date.strftime('%d-%m-%Y'),
            }, ensure_ascii=False))

    if lines:
        with write_lock:
            with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
                f.write('\n'.join(lines) + '\n')
    return len(lines)


def ContinueScraping():
    ids_done = set()
    if not os.path.exists(IDS_DONE_FILE):
        return ids_done
    with open(IDS_DONE_FILE, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ids_done.add(int(line))
            except ValueError:
                continue
    return ids_done


def ProcessWithToken(owners, token, progress):
    session = requests.Session()
    try:
        for owner in owners:
            try:
                offset = 0
                count, data = GetPosts(session, owner, offset, token)
                if count is None:
                    continue

                if count > 100 and CheckDates(data):
                    WriteToFile(data, owner)
                    for _ in range(count // 100):
                        offset += 100
                        _, data = GetPosts(session, owner, offset, token)
                        if not data:
                            break
                        n = WriteToFile(data, owner)
                        if n < 100:
                            break
            except Exception as e:
                log.warning(f"owner={owner}: {e}")
            finally:
                progress.update(1)
                with write_lock:
                    with open(IDS_DONE_FILE, 'a', encoding='utf-8') as f_log:
                        f_log.write(f'{owner}\n')
    finally:
        session.close()


def main():
    if not TOKENS:
        raise RuntimeError("Не найдено ни одного TOKEN_* в окружении")

    ids = CetGroups()
    ids_done = ContinueScraping()
    ids_left = [i for i in ids if i not in ids_done]

    print(f'Всего пабликов: {len(ids)}')
    print(f'Обработано ранее: {len(ids_done)}')
    print(f'Осталось: {len(ids_left)}')

    if not ids_left:
        print('Все паблики уже обработаны.')
        return

    num_threads = len(TOKENS)
    chunk_size = len(ids_left) // num_threads if ids_left else 0
    id_chunks = [ids_left[i * chunk_size:(i + 1) * chunk_size] for i in range(num_threads)]
    id_chunks[-1].extend(ids_left[num_threads * chunk_size:])

    with tqdm(total=len(ids_left), desc="Обработка пабликов") as progress:
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [
                executor.submit(ProcessWithToken, id_chunks[i], TOKENS[i], progress)
                for i in range(num_threads)
            ]
            concurrent.futures.wait(futures)


if __name__ == "__main__":
    main()
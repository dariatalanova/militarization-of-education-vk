"""Скачивание фото по ссылкам VK в память (на диск не сохраняются), в несколько потоков."""
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image

_local = threading.local()


def Session():
    if not hasattr(_local, 's'):
        _local.s = requests.Session()
        _local.s.headers['User-Agent'] = 'Mozilla/5.0'
    return _local.s


def Fetch(urls, retries=3):
    # первая рабочая ссылка из urls -> (PIL.Image или None, текст ошибки)
    error = 'нет ссылки'
    for url in [u for u in urls if isinstance(u, str) and u]:
        for attempt in range(retries):
            try:
                r = Session().get(url, timeout=30)
                if r.status_code == 200:
                    return Image.open(io.BytesIO(r.content)).convert('RGB'), None
                error = f'HTTP {r.status_code}'
                if r.status_code in (403, 404, 410):
                    break   # ссылка мертва
            except Exception as e:  # noqa: BLE001
                error = f'{type(e).__name__}: {e}'[:200]
            time.sleep(1 + 2 * attempt)
    return None, error


def FetchAll(rows, columns, threads=16):
    # rows: DataFrame; columns: столбцы со ссылками по порядку предпочтения -> список (image, error)
    with ThreadPoolExecutor(threads) as pool:
        return list(pool.map(lambda r: Fetch([getattr(r, c) for c in columns]), rows.itertuples()))

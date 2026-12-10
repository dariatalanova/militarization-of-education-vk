"""Контракты школ (44-ФЗ и 223-ФЗ) по ИНН из API проекта «Госзатраты» (openapi.clearspending.ru).

Школы — паблики финального датасета с типом «школа» и «школа_детсад» и известным ИНН
(data/events/final/publics.csv). Период по умолчанию — контракты, подписанные в 2022–2023 годах:
данные «Госзатрат» обрываются в середине 2024 года.

    python3.11 scripts/scraping-procurement/get_contracts.py fetch [--limit N] [--rps 1]
        скачивание; дописывает в raw, можно прерывать и запускать снова — готовые ИНН пропускаются
    python3.11 scripts/scraping-procurement/get_contracts.py fetch --retry
        повтор ИНН, которые закончились ошибкой
    python3.11 scripts/scraping-procurement/get_contracts.py build
        таблицы contracts.csv.gz (строка = контракт) и products.csv.gz (строка = позиция контракта)

API отдаёт по 50 контрактов на страницу; если у заказчика нет контрактов за период — 404 «Data not found.»
У API есть лимит частоты: ~100 запросов за несколько секунд дают HTTP 429, после чего IP на время перестаёт
получать ответы. Поэтому запросы всех потоков идут через общий ограничитель (--rps, по умолчанию 1 в секунду),
а при 429 или таймауте все потоки вместе ждут (2, 4, 8 … до 10 минут). Если подряд не удалось MAX_FAILED_INNS
ИНН, сбор останавливается: запустить позже, ИНН с ошибкой повторить через --retry.
Из сырых записей убираются тяжёлые служебные поля (этапы исполнения, файлы, сканы) и ФИО контактных лиц
поставщиков: они не нужны для анализа и являются персональными данными.
"""
import os
import re
import csv
import gzip
import json
import math
import time
import argparse
import threading
import concurrent.futures
from datetime import datetime, date

import requests

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
PUBLICS_FILE = os.path.join(ROOT, 'data', 'events', 'final', 'publics.csv')
OUT_DIR = os.path.join(ROOT, 'data', 'procurement')

API = 'https://openapi.clearspending.ru/restapi/v3/contracts/search/'
PER_PAGE = 50
INSTITUTION_TYPES = ['школа', 'школа_детсад']
DATE_FROM, DATE_TO = date(2022, 1, 1), date(2023, 12, 31)

# поля контракта, которые сохраняем (остальное — служебное или тяжёлое: contractProcedure ~40% объёма)
KEEP = ['id', 'regNum', 'number', 'versionNumber', 'fz', 'signDate', 'publishDate', 'protocolDate', 'price',
        'currency', 'regionCode', 'placingWayCode', 'placing', 'currentContractStage', 'customer', 'suppliers',
        'products', 'execution', 'finances', 'foundation', 'singleCustomerReason', 'documentBase', 'contractUrl']
# персональные данные в карточке поставщика
SUPPLIER_DROP = ['contactInfo', 'contactPhone', 'contactEMail', 'lastName', 'firstName', 'middleName']

STATUS_FIELDS = ['inn', 'status', 'total', 'saved', 'pages', 'fetched_at']
MAX_FAILED_INNS = 20
local = threading.local()


class RateLimiter:
    # общий для всех потоков: не чаще rps запросов в секунду; Pause() — общая пауза после 429/таймаута
    def __init__(self, rps):
        self.interval = 1 / rps
        self.next_time = 0.0
        self.lock = threading.Lock()

    def Wait(self):
        with self.lock:
            now = time.time()
            wait = max(0.0, self.next_time - now)
            self.next_time = max(now, self.next_time) + self.interval
        time.sleep(wait)

    def Pause(self, seconds):
        with self.lock:
            self.next_time = max(self.next_time, time.time() + seconds)


limiter = RateLimiter(1.0)


def Paths(date_from, date_to):
    period = f'{date_from.year}-{date_to.year}'
    return {'raw': os.path.join(OUT_DIR, f'contracts_raw_{period}.jsonl.gz'),
            'status': os.path.join(OUT_DIR, f'status_{period}.csv'),
            'contracts': os.path.join(OUT_DIR, f'contracts_{period}.csv.gz'),
            'products': os.path.join(OUT_DIR, f'products_{period}.csv.gz')}


def Schools():
    # ИНН школ -> {public_ids, institution_type, region}; у одного ИНН может быть несколько пабликов.
    # Без pandas: fetch запускается и на сервере, где его нет
    schools = {}
    with open(PUBLICS_FILE, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            inn = (row.get('inn') or '').strip()
            if row.get('kept') != 'True' or row.get('institution_type') not in INSTITUTION_TYPES \
                    or not re.fullmatch(r'\d{10}', inn):
                continue
            school = schools.setdefault(inn, {'ids': [], 'institution_type': row['institution_type'],
                                              'region': row.get('region', '')})
            school['ids'].append(int(row['id']))
    for school in schools.values():
        school['public_ids'] = ';'.join(map(str, sorted(school.pop('ids'))))
    return dict(sorted(schools.items()))


def Session():
    if not hasattr(local, 'session'):
        local.session = requests.Session()
        local.session.headers['User-Agent'] = 'Mozilla/5.0 (research script)'
    return local.session


def GetPage(inn, page, date_from, date_to, attempts=8):
    # одна страница; None — у заказчика нет контрактов за период
    params = {'customerinn': inn, 'daterange': f'{date_from:%d.%m.%Y}-{date_to:%d.%m.%Y}',
              'sort': 'signDate', 'page': page}
    for attempt in range(attempts):
        limiter.Wait()
        try:
            r = Session().get(API, params=params, timeout=(10, 60))
            if r.status_code == 404 and 'not found' in r.text.lower():
                return None
            if r.status_code == 200:
                return r.json()['contracts']
            error = f'HTTP {r.status_code}'
        except (requests.RequestException, ValueError, KeyError) as e:
            error = type(e).__name__
        if attempt < attempts - 1:
            pause = min(60 * 2 ** attempt, 600)  # 1, 2, 4, 8, 10, 10 … минут
            print(f'  {error} на {inn} (стр. {page}): пауза {pause // 60} мин', flush=True)
            limiter.Pause(pause)
    raise RuntimeError(error)


def Trim(contract):
    c = {k: contract[k] for k in KEEP if k in contract}
    c['suppliers'] = [{k: v for k, v in s.items() if k not in SUPPLIER_DROP} for s in c.get('suppliers') or []]
    return c


def FetchInn(inn, date_from, date_to):
    # все страницы одного заказчика; дубли между страницами убираем по id
    first = GetPage(inn, 1, date_from, date_to)
    if first is None:
        return inn, 'not_found', 0, [], 0
    total = int(first['total'])
    pages = math.ceil(total / PER_PAGE)
    contracts = {c.get('id') or c.get('regNum'): Trim(c) for c in first['data']}
    for page in range(2, pages + 1):
        data = GetPage(inn, page, date_from, date_to)
        for c in (data or {}).get('data', []):
            contracts[c.get('id') or c.get('regNum')] = Trim(c)
    return inn, 'ok', total, list(contracts.values()), pages


def ReadStatus(path):
    if not os.path.exists(path):
        return {}
    with open(path, newline='', encoding='utf-8') as f:
        return {row['inn']: row for row in csv.DictReader(f)}  # последняя запись по ИНН


def Fetch(date_from, date_to, limit=None, workers=2, retry=False):
    os.makedirs(OUT_DIR, exist_ok=True)
    paths = Paths(date_from, date_to)
    schools = Schools()
    status = ReadStatus(paths['status'])
    done = {inn for inn, row in status.items() if row['status'] in ('ok', 'not_found')}
    failed = {inn for inn, row in status.items() if row['status'] == 'error'}
    todo = [inn for inn in schools if inn not in done and (retry or inn not in failed)]
    if limit:
        todo = todo[:limit]
    print(f'ИНН школ: {len(schools):,}; готово: {len(done):,}; с ошибкой: {len(failed):,}; '
          f'сейчас скачиваем: {len(todo):,} (не чаще {1 / limiter.interval:g} запроса/с)', flush=True)

    new_status = not os.path.exists(paths['status'])
    start, n_done, n_contracts, n_errors, failed_in_row = time.time(), 0, 0, 0, 0
    with open(paths['status'], 'a', newline='', encoding='utf-8') as status_file, \
            concurrent.futures.ThreadPoolExecutor(workers) as pool:
        writer = csv.DictWriter(status_file, STATUS_FIELDS)
        if new_status:
            writer.writeheader()
        futures = {pool.submit(FetchInn, inn, date_from, date_to): inn for inn in todo}
        for future in concurrent.futures.as_completed(futures):
            inn = futures[future]
            row = {'inn': inn, 'fetched_at': datetime.now().isoformat(timespec='seconds')}
            try:
                _, state, total, contracts, pages = future.result()
                if contracts:
                    # отдельный gzip-член на ИНН: при обрыве теряется только последний
                    with gzip.open(paths['raw'], 'at', encoding='utf-8') as raw:
                        for c in contracts:
                            raw.write(json.dumps({'inn': inn, 'contract': c}, ensure_ascii=False) + '\n')
                row.update(status=state, total=total, saved=len(contracts), pages=pages)
                n_contracts += len(contracts)
                failed_in_row = 0
            except Exception as e:
                row.update(status='error', total='', saved=0, pages=f'{type(e).__name__}: {e}')
                n_errors += 1
                failed_in_row += 1
            # статус пишем после raw: ИНН без статуса при следующем запуске скачается заново (дубли уберёт build)
            writer.writerow(row)
            status_file.flush()
            n_done += 1
            if n_done % 100 == 0 or n_done == len(todo):
                rate = n_done / (time.time() - start)
                eta = (len(todo) - n_done) / rate / 3600 if rate else 0
                print(f'{datetime.now():%H:%M} {n_done:,}/{len(todo):,} ИНН, {rate:.2f} ИНН/с, осталось ~{eta:.1f} ч; '
                      f'контрактов: {n_contracts:,}; ошибок: {n_errors}', flush=True)
            if failed_in_row >= MAX_FAILED_INNS:
                print(f'{failed_in_row} ИНН подряд с ошибкой — API недоступен, останавливаюсь. '
                      f'Запустить позже; ИНН с ошибкой: fetch --retry', flush=True)
                for f in futures:
                    f.cancel()
                break


def ReadRaw(path):
    # последний gzip-член может быть оборван, если сбор прервали во время записи
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        try:
            for line in f:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    pass
        except (EOFError, gzip.BadGzipFile):
            print('raw-файл оборван в конце — последний ИНН будет скачан заново при следующем fetch')


def Name(value):
    # справочные поля бывают строкой или словарём {code, name}
    return value.get('name', '') if isinstance(value, dict) else (value or '')


def Build(date_from, date_to):
    import pandas as pd
    paths = Paths(date_from, date_to)
    schools = Schools()
    contracts, products = {}, {}
    for record in ReadRaw(paths['raw']):
        inn, c = record['inn'], record['contract']
        key = (inn, c.get('regNum') or c.get('id'))
        suppliers = c.get('suppliers') or []
        items = c.get('products') or []
        customer = c.get('customer') or {}
        school = schools.get(inn, {})
        contracts[key] = {
            'inn': inn,
            'public_ids': school.get('public_ids', ''),
            'institution_type': school.get('institution_type', ''),
            'region': school.get('region', ''),
            'customer_name': customer.get('fullName', ''),
            'reg_num': c.get('regNum', ''),
            'number': c.get('number', ''),
            'fz': c.get('fz', ''),
            'sign_date': (c.get('signDate') or '')[:10],
            'price': c.get('price'),
            'currency': Name(c.get('currency')),
            'placing_way': c.get('placingWayCode', ''),
            'stage': c.get('currentContractStage', ''),
            'n_suppliers': len(suppliers),
            'supplier_inn': (suppliers[0].get('inn', '') if suppliers else ''),
            'supplier_name': (suppliers[0].get('organizationName', '') if suppliers else ''),
            'n_products': len(items),
            'product_main': (items[0].get('name', '') if items else ''),
            'okpd2_main': ((items[0].get('OKPD2') or {}).get('code', '') if items else ''),
            'single_customer_reason': Name(c.get('singleCustomerReason')),
            'document_base': c.get('documentBase', ''),
            'contract_url': c.get('contractUrl', ''),
        }
        products[key] = [{
            'inn': inn,
            'reg_num': c.get('regNum', ''),
            'sign_date': (c.get('signDate') or '')[:10],
            'n': n,
            'name': p.get('name', ''),
            'okpd2_code': (p.get('OKPD2') or {}).get('code', ''),
            'okpd2_name': (p.get('OKPD2') or {}).get('name', ''),
            'quantity': p.get('quantity', ''),
            'okei': (p.get('OKEI') or {}).get('name', ''),
            'price': p.get('price'),
            'sum': p.get('sum'),
        } for n, p in enumerate(items, 1)]

    df = pd.DataFrame(contracts.values()).sort_values(['inn', 'sign_date'])
    df.to_csv(paths['contracts'], index=False, compression='gzip')
    items = pd.DataFrame([p for ps in products.values() for p in ps])
    items.to_csv(paths['products'], index=False, compression='gzip')

    status = pd.DataFrame(ReadStatus(paths['status']).values())
    print(f'Контрактов: {len(df):,} у {df.inn.nunique():,} школ; позиций: {len(items):,}')
    print(f'ИНН по статусу: {status.status.value_counts().to_dict() if len(status) else {}} из {len(schools):,}')
    print(f'Сумма контрактов: {df.price.sum() / 1e9:,.1f} млрд руб.; по закону: {df.fz.value_counts().to_dict()}')
    print(f'-> {paths["contracts"]}\n-> {paths["products"]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['fetch', 'build'])
    parser.add_argument('--limit', type=int, help='скачать не больше N ИНН (проба)')
    parser.add_argument('--workers', type=int, default=2, help='параллельных потоков (частоту всё равно держит --rps)')
    parser.add_argument('--rps', type=float, default=1.0, help='не больше запросов в секунду на все потоки')
    parser.add_argument('--retry', action='store_true', help='повторить ИНН со статусом error')
    parser.add_argument('--from', dest='date_from', type=date.fromisoformat, default=DATE_FROM)
    parser.add_argument('--to', dest='date_to', type=date.fromisoformat, default=DATE_TO)
    args = parser.parse_args()
    limiter = RateLimiter(args.rps)
    if args.command == 'fetch':
        Fetch(args.date_from, args.date_to, args.limit, args.workers, args.retry)
    else:
        Build(args.date_from, args.date_to)

"""Текстовый кодировщик MetaCLIP 2 для запросов поиска по фото.

Фото закодированы визуальной частью модели facebook/metaclip-2-worldwide-huge-378 (embed_photos.py),
поэтому запросы кодируются текстовой частью той же модели: только тогда векторы лежат в одном пространстве.
Модель выложена одним чекпойнтом (7,4 GB, обе части в fp32); для поиска нужна только текстовая часть:
1,23 млрд параметров, из них 0,92 млрд — словарь на 900 тыс. токенов (300+ языков). В fp16 это ~2,5 GB.
Полный чекпойнт не скачивается: из файлов safetensors по HTTP Range берутся только тензоры текстовой части
(4,9 GB в fp32), кусками по 64 MB, и сразу переводятся в fp16 — на диск ложатся только итоговые ~2,5 GB.

    .venv/bin/python rag_tool/photo_search/search/text_encoder.py export
        один раз: сохранить текстовую часть в fp16 в data/models/metaclip2-h378-text/
    .venv/bin/python rag_tool/photo_search/search/text_encoder.py encode "дети плетут маскировочную сеть"
        проверка: размерность, норма и время кодирования

В коде поиска:  from text_encoder import Encode;  vectors = Encode(['запрос 1', 'запрос 2'])
Токенизация и нормировка — как в sanity_check.py (padding до 77 токенов, L2-нормировка).
"""
import os
import sys
import json
import time
import struct
import threading
import argparse
from functools import lru_cache

import numpy as np
import requests
import torch

MODEL = 'facebook/metaclip-2-worldwide-huge-378'
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')
LOCAL_DIR = os.path.join(ROOT, 'data', 'models', 'metaclip2-h378-text')
MAX_LENGTH = 77
TEXT_PREFIXES = ('text_model.', 'text_projection.')
CHUNK = 64 * 2 ** 20
DTYPES = {'F32': np.float32, 'F16': np.float16}


def Device():
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def FileUrl(name):
    return f'https://huggingface.co/{MODEL}/resolve/main/{name}'


def ReadRange(url, start, end, on_chunk, attempts=5):
    # байты [start, end) кусками; при обрыве продолжаем с последнего полученного байта
    pos = start
    for attempt in range(attempts):
        try:
            with requests.get(url, headers={'Range': f'bytes={pos}-{end - 1}'}, stream=True, timeout=60) as r:
                r.raise_for_status()
                for chunk in r.iter_content(CHUNK):
                    on_chunk(chunk)
                    pos += len(chunk)
            if pos == end:
                return
        except requests.RequestException as e:
            print(f'  обрыв на {pos - start:,} из {end - start:,} байт ({type(e).__name__}), продолжаю', flush=True)
            time.sleep(2 ** attempt)
    raise RuntimeError(f'не удалось скачать {url} [{start}, {end})')


def ReadHeader(url):
    raw = b''.join(requests.get(url, headers={'Range': 'bytes=0-7'}, timeout=60).iter_content())
    size = struct.unpack('<Q', raw)[0]
    header = json.loads(requests.get(url, headers={'Range': f'bytes=8-{7 + size}'}, timeout=60).content)
    return header, 8 + size


def DownloadTensor(url, data_start, info):
    # тензор fp32 -> fp16 по кускам; хвост куска, не кратный 4 байтам, переносится в следующий
    n_bytes = info['data_offsets'][1] - info['data_offsets'][0]
    source = DTYPES[info['dtype']]
    out = np.empty(n_bytes // np.dtype(source).itemsize, dtype=np.float16)
    state = {'done': 0, 'tail': b''}

    def OnChunk(chunk):
        data = state['tail'] + chunk
        usable = len(data) - len(data) % np.dtype(source).itemsize
        values = np.frombuffer(data[:usable], dtype=source)
        out[state['done']:state['done'] + len(values)] = values
        state['done'] += len(values)
        state['tail'] = data[usable:]

    ReadRange(url, data_start + info['data_offsets'][0], data_start + info['data_offsets'][1], OnChunk)
    assert state['done'] == len(out) and not state['tail']
    return torch.from_numpy(out.reshape(info['shape']))


def Export():
    from transformers import AutoTokenizer, MetaClip2Config, MetaClip2TextModelWithProjection

    index = requests.get(FileUrl('model.safetensors.index.json'), timeout=60).json()['weight_map']
    files = sorted({f for k, f in index.items() if k.startswith(TEXT_PREFIXES)})
    state, started = {}, time.time()
    for name in files:
        url = FileUrl(name)
        header, data_start = ReadHeader(url)
        tensors = {k: v for k, v in header.items() if k.startswith(TEXT_PREFIXES)}
        total = sum(v['data_offsets'][1] - v['data_offsets'][0] for v in tensors.values())
        print(f'{name}: {len(tensors)} тензоров текстовой части, {total / 1e9:.2f} GB', flush=True)
        for key, info in tensors.items():
            state[key] = DownloadTensor(url, data_start, info)
        print(f'  готово, прошло {(time.time() - started) / 60:.1f} мин', flush=True)

    # модель собирается без выделения памяти под случайные веса (meta), веса подставляются из state
    config = MetaClip2Config.from_pretrained(MODEL)
    text_config = config.text_config
    text_config.projection_dim = config.projection_dim
    with torch.device('meta'):
        model = MetaClip2TextModelWithProjection(text_config)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    # position_ids — буфер, а не вес: в чекпойнте его может не быть
    missing = [k for k in missing if not k.endswith('position_ids')]
    if missing or unexpected:
        sys.exit(f'Веса не совпали с архитектурой: нет {missing[:5]}, лишние {unexpected[:5]}')
    if hasattr(model.text_model.embeddings, 'position_ids'):
        model.text_model.embeddings.register_buffer(
            'position_ids', torch.arange(text_config.max_position_embeddings).unsqueeze(0), persistent=False)
    model = model.to(torch.float16).eval()

    os.makedirs(LOCAL_DIR, exist_ok=True)
    model.save_pretrained(LOCAL_DIR)
    AutoTokenizer.from_pretrained(MODEL).save_pretrained(LOCAL_DIR)
    n_params = sum(p.numel() for p in model.parameters())
    size = sum(os.path.getsize(os.path.join(LOCAL_DIR, f)) for f in os.listdir(LOCAL_DIR)) / 1e9
    print(f'Текстовая часть: {n_params / 1e9:.2f} млрд параметров, fp16 -> {LOCAL_DIR} ({size:.1f} GB), '
          f'{(time.time() - started) / 60:.1f} мин')


_LOAD_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _Load(device):
    from transformers import AutoTokenizer, MetaClip2TextModelWithProjection
    if not os.path.exists(os.path.join(LOCAL_DIR, 'config.json')):
        sys.exit(f'Нет {LOCAL_DIR}: скачать готовую (.venv/bin/hf download daritalan/metaclip2-h378-text '
                 f'--local-dir data/models/metaclip2-h378-text) или собрать заново (text_encoder.py export)')
    # fp16, в том числе на CPU Mac: в fp32 модель заняла бы 4,9 GB, а на Mac с 8 GB это слишком много.
    # На CPU Linux (HF Space, 32 GB) — fp32: обычные x86-процессоры считают fp16 очень медленно
    dtype = torch.float32 if device == 'cpu' and sys.platform.startswith('linux') else torch.float16
    start = time.time()
    model = MetaClip2TextModelWithProjection.from_pretrained(LOCAL_DIR, dtype=dtype).to(device).eval()
    loaded = time.time()
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_DIR)
    print(f'text_encoder: модель {loaded - start:.1f} с, токенизатор {time.time() - loaded:.1f} с '
          f'({device}, {dtype})', flush=True)
    return model, tokenizer, device


def Load(device=None):
    # с замком: интерфейс в Space начинает загрузку при старте (space/serve.py), и первый посетитель,
    # пришедший раньше её конца, ждёт ту же загрузку, а не запускает вторую
    with _LOAD_LOCK:
        return _Load(device or Device())


@torch.no_grad()
def Encode(texts, device=None):
    # тексты -> np.float32 (n, 1024), L2-нормированные
    model, tokenizer, device = Load(device)
    batch = tokenizer(list(texts), padding='max_length', truncation=True, max_length=MAX_LENGTH,
                      return_tensors='pt').to(device)
    feats = model(**batch).text_embeds
    return torch.nn.functional.normalize(feats.float(), dim=-1).cpu().numpy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('export', help='скачать текстовую часть модели и сохранить в fp16')
    encode = sub.add_parser('encode', help='закодировать запросы (проверка)')
    encode.add_argument('texts', nargs='+')
    args = parser.parse_args()

    if args.command == 'export':
        Export()
    else:
        start = time.time()
        Load()
        print(f'Модель загружена за {time.time() - start:.1f} с на {Load()[2]}')
        start = time.time()
        vectors = Encode(args.texts)
        print(f'{len(args.texts)} запрос(а) за {time.time() - start:.2f} с; форма {vectors.shape}, '
              f'нормы {np.linalg.norm(vectors, axis=1).round(3)}')

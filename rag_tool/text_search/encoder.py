"""Кодировщик текстов BAAI/bge-m3 (плотные векторы): для постов (embed_posts.py, GPU) и для запросов (retrieve.py, CPU).

Посты и запросы кодируются одной и той же функцией Encode: вектор — скрытое состояние токена [CLS] последнего слоя,
L2-нормированное, размерность 1024 (так bge-m3 считает dense-векторы; инструкция перед запросом не нужна).
Модель многоязычная, поэтому английский запрос находит русские посты.

    from encoder import Encode
    vectors = Encode(['что школы отправляют на фронт'])          # (1, 1024) float32

    .venv/bin/python rag_tool/text_search/encoder.py "что школы отправляют на фронт"   # проверка: форма, норма, время
"""
import sys
import time
from functools import lru_cache

import numpy as np
import torch

MODEL = 'BAAI/bge-m3'
DIM = 1024
MAX_TOKENS = 2048          # длиннее обрезается: 99 % постов короче ~700 токенов
BATCH_TOKENS = 16_384      # токенов в пакете (длина самого длинного текста пакета × число текстов)


def Device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def Load(device=None):
    # модель и токенизатор загружаются один раз на процесс; на GPU — fp16, на CPU — fp32
    return _Load(device or Device())


@lru_cache(maxsize=2)
def _Load(device):
    from transformers import AutoModel, AutoTokenizer
    dtype = torch.float16 if device == 'cuda' else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, dtype=dtype).to(device).eval()
    return tokenizer, model, device


def Batches(lengths, batch_tokens):
    # пакеты из подряд идущих текстов: длина самого длинного × число текстов не больше batch_tokens.
    # Тексты лучше заранее отсортировать по длине, тогда в пакете мало паддинга
    batch, longest = [], 0
    for i, n in enumerate(lengths):
        if batch and max(longest, n) * (len(batch) + 1) > batch_tokens:
            yield batch
            batch, longest = [], 0
        batch.append(i)
        longest = max(longest, n)
    if batch:
        yield batch


@torch.no_grad()
def Encode(texts, max_tokens=MAX_TOKENS, batch_tokens=BATCH_TOKENS, device=None):
    """Тексты -> L2-нормированные векторы float32 (n × 1024) в том же порядке."""
    tokenizer, model, device = Load(device)
    ids = tokenizer(list(texts), truncation=True, max_length=max_tokens)['input_ids']
    order = np.argsort([-len(x) for x in ids], kind='stable')   # длинные вперёд: меньше паддинга
    out = np.zeros((len(ids), DIM), dtype=np.float32)
    for batch in Batches([len(ids[i]) for i in order], batch_tokens):
        rows = order[batch]
        enc = tokenizer.pad({'input_ids': [ids[i] for i in rows]}, return_tensors='pt').to(device)
        cls = model(**enc).last_hidden_state[:, 0]
        out[rows] = torch.nn.functional.normalize(cls.float(), dim=-1).cpu().numpy()
    return out


def Truncated(texts, max_tokens=MAX_TOKENS):
    # сколько текстов длиннее max_tokens (обрезаются при кодировании)
    tokenizer = Load()[0]
    return sum(len(x) > max_tokens for x in tokenizer(list(texts))['input_ids'])


if __name__ == '__main__':
    queries = sys.argv[1:] or ['что школы отправляют на фронт']
    start = time.time()
    Load()
    print(f'модель загружена за {time.time() - start:.1f} с ({Device()})')
    start = time.time()
    vectors = Encode(queries)
    print(f'{vectors.shape}, нормы {np.linalg.norm(vectors, axis=1).round(4)}, {time.time() - start:.2f} с')

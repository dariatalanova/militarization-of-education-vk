"""Чистка расшифровок писем от повторов, которые дописала VLM при зацикливании.

Жадная генерация иногда зацикливается и повторяет текст до лимита токенов. Повторы бывают трёх видов:
    слово:        «школа, магазин, магазин, магазин, …»
    фраза:        «… это повредит тебе, хотя строится это повредит тебе, хотя строится …»
    письмо:       то же письмо ещё раз после ---, дословно или с небольшими изменениями
Что делает скрипт:
    1. Подряд идущие повторы куска текста схлопываются в одну копию: кусок до 7 слов — если он повторён
       3 раза и больше («Спасибо! Спасибо!», «мы верим в Вас, мы верим в Вас!» остаются), длиннее — если 2 раза. Оборванная копия в самом конце
       (ответ упёрся в лимит токенов) тоже убирается.
    2. Письма (части между строками ---), почти совпадающие с одним из предыдущих (сходство слов >= --similar),
       выбрасываются; последнее письмо в оборванном ответе сравнивается с началом предыдущих.
Слова сравниваются без регистра и знаков препинания. Выдуманный текст, который не повторяется, так не найти:
его ищет ручная разметка (review.py).

Вход: transcripts_TAG.jsonl и sample.csv из одной папки. Выход: letters_TAG.csv в той же папке — одна строка на фото:
    photo_id, event_id, owner_id, post_id, type, author, readable, hit_limit, tokens,
    loops (сколько повторов схлопнуто), dropped_letters (сколько писем-копий выброшено), cleaned (что-то убрано),
    words_raw, words (слов до и после, без [...]), repeated_raw, repeated (доля повторных 6-грамм до и после),
    n_letters, text (очищенный текст)

    python rag_tool/letters/clean.py --dir /scratch/$USER/letters/top_1k --tag qwen3vl8b_rp105
    python rag_tool/letters/clean.py --test      # примеры
"""
import argparse
import difflib
import json
import os
import re

import pandas as pd

SEPARATOR = '---'
MAX_UNIT = 60          # самый длинный повторяющийся кусок в словах; письма целиком ловит шаг 2
MIN_UNIT_TWICE = 8     # кусок короче повторён дважды — это может быть сам ребёнок: «мы верим в Вас, мы верим в Вас!»
WORD = re.compile(r'\S+')


def Norm(token):
    # слово для сравнения: без регистра, ё -> е, без знаков препинания по краям
    return token.lower().replace('ё', 'е').strip('.,!?;:…"«»()—–-') or token


def Collapse(norm):
    """-> (номера оставленных слов, сколько повторов схлопнуто)"""
    n, i, keep, loops = len(norm), 0, [], 0
    while i < n:
        for unit in range(1, min(MAX_UNIT, (n - i) // 2) + 1):
            if norm[i + unit] != norm[i]:   # быстрая проверка до сравнения срезов
                continue
            copies = 1
            while i + (copies + 1) * unit <= n and norm[i + copies * unit:i + (copies + 1) * unit] == norm[i:i + unit]:
                copies += 1
            if copies < 2:
                continue
            end = i + copies * unit
            tail = 0
            while end + tail < n and tail < unit and norm[end + tail] == norm[i + tail]:
                tail += 1
            if end + tail == n - 1 and tail < unit and norm[i + tail].startswith(norm[-1]):
                tail += 1   # последнее слово оборвано: «магазин, мага»
            cut = tail > 0 and end + tail == n   # оборванная копия в конце ответа — тоже копия
            if copies + cut < (3 if unit < MIN_UNIT_TWICE else 2):
                continue
            if cut:
                end = n
            keep.extend(range(i, i + unit))
            i, loops = end, loops + 1
            break
        else:
            keep.append(i)
            i += 1
    return keep, loops


def Rebuild(text, spans, keep):
    # текст из оставленных слов с исходными пробелами и переносами строк перед каждым словом
    parts = []
    for k, idx in enumerate(keep):
        start = spans[idx][0]
        gap = text[spans[idx - 1][1]:start] if idx > 0 else ''
        parts.append((gap if k > 0 else '') + text[start:spans[idx][1]])
    return ''.join(parts)


def SplitLetters(text):
    return [p.strip() for p in re.split(rf'^\s*{SEPARATOR}\s*$', text, flags=re.M) if p.strip()]


def Similar(a, b):
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def DropCopies(letters, truncated, threshold):
    """-> (письма без копий, сколько выброшено)"""
    kept, kept_norm = [], []
    for k, letter in enumerate(letters):
        norm = [Norm(w) for w in WORD.findall(letter)]
        last_cut = truncated and k == len(letters) - 1
        # оборванное последнее письмо сравнивается с началом предыдущих той же длины в буквах
        start = ' '.join(norm)
        copy = any(Similar(norm, prev) >= threshold
                   or (last_cut and Similar(start, ' '.join(prev)[:len(start)]) >= threshold)
                   for prev in kept_norm)
        if not copy:
            kept.append(letter)
            kept_norm.append(norm)
    return kept, len(letters) - len(kept)


def Repeated(norm, n=6):
    # доля n-грамм, которые уже встречались раньше в том же тексте
    grams = [tuple(norm[i:i + n]) for i in range(len(norm) - n + 1)]
    return round(1 - len(set(grams)) / len(grams), 3) if grams else 0.0


def Words(norm):
    return sum(1 for w in norm if w != SEPARATOR and not re.fullmatch(r'\[?\.\.\.\]?|\[…\]', w))


def Clean(text, truncated, threshold=0.85):
    text = text or ''
    spans = [m.span() for m in WORD.finditer(text)]
    norm = [Norm(text[a:b]) for a, b in spans]
    keep, loops = Collapse(norm)
    letters, dropped = DropCopies(SplitLetters(Rebuild(text, spans, keep)), truncated, threshold)
    clean = f'\n{SEPARATOR}\n'.join(letters)
    norm_clean = [Norm(w) for w in WORD.findall(clean)]
    return {'loops': loops, 'dropped_letters': dropped, 'cleaned': bool(loops or dropped),
            'words_raw': Words(norm), 'words': Words(norm_clean),
            'repeated_raw': Repeated(norm), 'repeated': Repeated(norm_clean),
            'n_letters': len(letters), 'text': clean}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dir', help='папка с sample.csv и transcripts_TAG.jsonl')
    parser.add_argument('--tag')
    parser.add_argument('--similar', type=float, default=0.85, help='сходство, с которого письмо считается копией')
    parser.add_argument('--test', action='store_true', help='прогнать на примерах и выйти')
    args = parser.parse_args()
    if args.test:
        return Selftest()
    if not (args.dir and args.tag):
        parser.error('нужны --dir и --tag')

    with open(os.path.join(args.dir, f'transcripts_{args.tag}.jsonl')) as f:
        records = [json.loads(line) for line in f if line.strip()]
    records = list({r['photo_id']: r for r in records}.values())   # при перезапуске фото могло записаться дважды
    ok = [r for r in records if not r.get('error')]
    sample = pd.read_csv(os.path.join(args.dir, 'sample.csv'), usecols=['photo_id', 'event_id', 'owner_id', 'post_id'])
    rows = [{'photo_id': r['photo_id'], 'type': r['type'], 'author': r['author'], 'readable': r['readable'],
             'hit_limit': r['hit_limit'], 'tokens': r['tokens'], **Clean(r['text'], r['hit_limit'], args.similar)}
            for r in ok]
    df = sample.merge(pd.DataFrame(rows), on='photo_id', how='inner')
    out = os.path.join(args.dir, f'letters_{args.tag}.csv')
    df.to_csv(out, index=False)

    hit = df[df.hit_limit]
    print(f'фото: {len(records)}, ошибок скачивания: {len(records) - len(ok)}, расшифровок: {len(df)}')
    print(f'упёрлись в лимит токенов: {len(hit)} ({len(hit) / len(df):.0%}); '
          f'из них почищено {hit.cleaned.sum()}, ничего не найдено {(~hit.cleaned).sum()}')
    print(f'почищено всего: {df.cleaned.sum()} (схлопнуты повторы: {(df.loops > 0).sum()}, '
          f'выброшены письма-копии: {(df.dropped_letters > 0).sum()}, писем выброшено {df.dropped_letters.sum()})')
    print(f'слов: {df.words_raw.sum()} -> {df.words.sum()}; медиана на фото {df.words_raw.median():.0f} -> '
          f'{df.words.median():.0f}; в упёршихся в лимит {hit.words_raw.median():.0f} -> {hit.words.median():.0f}')
    print(f'доля повторных 6-грамм, медиана в упёршихся в лимит: {hit.repeated_raw.median():.2f} -> '
          f'{hit.repeated.median():.2f}; после чистки > 0.3 осталось у {(df.repeated > 0.3).sum()} фото')
    print(f'пустой текст после чистки: {(df.words == 0).sum()}')
    print(out)


def Selftest():
    for text, truncated in [
        ('Дорогой солдат!\nУ нас есть школа, магазин, магазин, магазин, магазин, мага', True),
        ('Спасибо! Спасибо! Я очень-очень горжусь тобой. Мы верим в Вас, мы верим в Вас!', False),
        ('это повредит тебе, хотя строится это повредит тебе, хотя строится это повредит тебе, хотя', True),
        ('Привет, солдат!\nМы тебя ждём.\n---\nПривет, солдат!\nМы тебя ждём!\n---\nПривет, сол', True),
        ('Здравствуй!\nЖелаю здоровья.\n---\nДорогой боец!\nВозвращайся домой живым.', False),
    ]:
        print(repr(text), '->', repr(Clean(text, truncated)['text']))


if __name__ == '__main__':
    main()

"""Проверка фрагментов писем по двум независимым прочтениям одного фото: остаётся только то, что совпало.

VLM на неразборчивом почерке не оставляет пробел, а дописывает правдоподобный текст, и каждый раз немного другой.
Поэтому фото читается дважды (transcribe.py --prompt fragments): целиком (--view full) и по половинам (--view top,
--view bottom, обе увеличены, почерк крупнее). Слово первого прочтения остаётся, если оно входит хотя бы в одну
последовательность из --min-words слов подряд, которая есть и во втором прочтении (обе половины вместе).
Оставшиеся слова, идущие подряд, — проверенный фрагмент. Полнота теряется, зато выдуманная середина письма,
которая в двух прочтениях разная, отсеивается.

Слова сравниваются без регистра, ё -> е, без знаков препинания по краям; [...] и --- разрывают фрагмент.
Не ловится: одинаковая выдумка в обоих прочтениях (та же модель может дважды написать один шаблон).

Кучи писем. Ручная проверка 48 фото (32B, top_500, 2026-12-16) показала, что все целиком выдуманные строки, прошедшие
сверку, — с фото кучи из 15–80 писем, снятой издалека: текст не прочесть, и модель в обоих прочтениях пишет одни и те
же шаблонные фразы («Здравствуйте, дорогие солдаты! Спасибо за то, что вы защищаете нашу страну»). Такое фото
узнаётся по прочтению целиком: строк-приветствий («Здравствуй…», «Дорогой…», «Уважаемый…», «Привет…») не меньше
--pile-greetings (4), и сама модель считает текст читаемым частично (READABLE не full). У такого фото фрагменты
обнуляются (pile=True; --keep-piles оставляет их). На 48 фото правило поймало 6 из 6 выдуманных и 4 из 42 честных
(тоже кучи, но разборчивые: их текст теряется). Замену отдельного слова на правдоподобное («не унывал» -> «не умирал»)
сверка не ловит: её надо учитывать как ошибку распознавания.

Вход: в --dir transcripts_TAGFULL.jsonl, transcripts_TAGTOP.jsonl, transcripts_TAGBOTTOM.jsonl, sample.csv.
Выход: verified_TAG.csv — одна строка на фото:
    photo_id, event_id, type, author, readable, greetings (строк-приветствий в прочтении целиком), pile (куча писем:
    фрагменты обнулены), words_full, words_halves (слов в прочтениях), words (проверенных), n_fragments,
    fragments (по одному в строке)

    python rag_tool/letters/verify.py --dir /scratch/$USER/letters/fragments_test --tag qwen3vl8b_frag
    python rag_tool/letters/verify.py --test
"""
import argparse
import json
import os
import re

import pandas as pd

BREAK = re.compile(r'^(\[\.\.\.\]|-{3,})$')
GREETING = re.compile(r'^(здравствуй|дорог|уважаем|привет|милый|родн)')   # начало письма


def Norm(token):
    return token.lower().replace('ё', 'е').strip('.,!?;:…"«»()—–-*❤️♡ ')


def Words(text):
    # текст -> список слов; None на месте разрыва ([...], ---), '\n' в конце каждой строки
    out = []
    for line in (text or '').splitlines():
        for token in line.split():
            out.append(None if BREAK.match(token) or not Norm(token) else token)
        out.append('\n')   # конец строки-фрагмента: разрывает фрагмент в выдаче, но не сравнение
    return out


def Grams(words, n):
    norm = [w and Norm(w) for w in words if w != '\n']   # None (разрыв) -> None
    grams = set()
    for i in range(len(norm) - n + 1):
        if all(norm[i:i + n]):
            grams.add(tuple(norm[i:i + n]))
    return grams


def Verify(text_a, text_b, min_words=3):
    """-> список проверенных фрагментов первого прочтения (строки)"""
    words = Words(text_a)
    other = Grams(Words(text_b), min_words)
    real = [i for i, w in enumerate(words) if w not in (None, '\n')]   # номера настоящих слов
    keep = set()
    for k in range(len(real) - min_words + 1):
        idx = real[k:k + min_words]
        if any(words[j] is None for j in range(idx[0], idx[-1] + 1)):   # n-грамма через разрыв
            continue
        if tuple(Norm(words[j]) for j in idx) in other:
            keep.update(idx)
    fragments, current = [], []
    for i, w in enumerate(words):
        if i in keep:
            current.append(w)
        elif current:   # фрагмент кончается на невзятом слове, разрыве или конце строки
            fragments.append(' '.join(current))
            current = []
    if current:
        fragments.append(' '.join(current))
    return fragments


def Greetings(text):
    """число строк, начинающихся с приветствия: на куче писем их много"""
    return sum(bool(GREETING.match(' '.join(Norm(t) for t in line.split()).strip())) for line in (text or '').splitlines())


def Load(path):
    with open(path) as f:
        return {r['photo_id']: r for r in map(json.loads, f) if not r.get('error')}


def Test():
    a = ('Дорогой солдат, мне 14 лет и я очень Вас люблю,\nвсё у нас хорошо, мы не боимся, потому что знаем, что\n'
         'вами русские солдаты защищают самые важные\nЯ в вас верю ❤️')
    b = ('Дорогой солдат, меня зовут [...]\nв свои 14 лет я желаю\nЕсли даже будет война, то я никогда не боюсь,\n'
         'потому что знаю, что наши русские солдаты самые сильные\nЯ в вас верю')
    got = Verify(a, b)
    print(got)
    assert got == ['Я в вас верю'], got   # выдуманные «мне 14 лет и я очень Вас люблю», «знаем», «вами» отсеяны
    assert 'потому что знаем, что' not in ' '.join(got)   # «знаем» против «знаю» — не совпало
    assert any('Я в вас верю' in f for f in got)
    assert Verify('мы хотим сказать вам спасибо', 'совсем другой текст') == []
    assert Verify('раз два [...] три четыре', 'раз два три четыре') == []   # разрыв не перескакивается
    assert Greetings('Здравствуйте, дорогие солдаты!\n«Дорогой боец,\nмы вас ждём\nУважаемый защитник') == 3
    assert Greetings('Мой дорогой солдат') == 0   # только начало строки
    print('ok')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dir')
    parser.add_argument('--tag', help='общая часть: читаются transcripts_TAG_{full,top,bottom}.jsonl')
    parser.add_argument('--min-words', type=int, default=3)
    parser.add_argument('--pile-greetings', type=int, default=4,
                        help='столько строк-приветствий при READABLE не full -> куча писем, фрагменты обнуляются')
    parser.add_argument('--keep-piles', action='store_true', help='не обнулять фрагменты куч (только пометить)')
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    if args.test:
        return Test()

    full, top, bottom = (Load(os.path.join(args.dir, f'transcripts_{args.tag}_{v}.jsonl')) for v in ('full', 'top', 'bottom'))
    sample = pd.read_csv(os.path.join(args.dir, 'sample.csv')).set_index('photo_id')
    rows = []
    for photo_id, r in full.items():
        halves = '\n---\n'.join((x.get(photo_id) or {}).get('text') or '' for x in (top, bottom))
        fragments = Verify(r.get('text'), halves, args.min_words)
        greetings = Greetings(r.get('text'))
        pile = greetings >= args.pile_greetings and r.get('readable') != 'full'
        if pile and not args.keep_piles:
            fragments = []
        rows.append({'photo_id': photo_id, 'event_id': sample.event_id.get(photo_id), 'type': r.get('type'),
                     'author': r.get('author'), 'readable': r.get('readable'), 'greetings': greetings, 'pile': pile,
                     'words_full': sum(w not in (None, '\n') for w in Words(r.get('text'))),
                     'words_halves': sum(w not in (None, '\n') for w in Words(halves)),
                     'words': sum(len(f.split()) for f in fragments), 'n_fragments': len(fragments),
                     'fragments': '\n'.join(fragments)})
    out = pd.DataFrame(rows)
    path = os.path.join(args.dir, f'verified_{args.tag}.csv')
    out.to_csv(path, index=False)
    print(f'фото: {len(out)}, куч писем (фрагменты {"оставлены" if args.keep_piles else "обнулены"}): {out.pile.sum()}, '
          f'с проверенными фрагментами: {(out.n_fragments > 0).sum()}; '
          f'слов: в прочтении целиком {out.words_full.sum()}, проверено {out.words.sum()} -> {path}')


if __name__ == '__main__':
    main()

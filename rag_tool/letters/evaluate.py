"""Итоги пилота по ручной разметке (labels_TAG.csv из review.py): сколько среди фото писем, как их находят VLM и
CLIP, сколько читается и насколько верна расшифровка, сколько GPU-времени займёт полный прогон.

    .venv/bin/python rag_tool/letters/evaluate.py --dir data/letters/pilot --tag qwen3vl8b
"""
import argparse
import json
import os

import numpy as np
import pandas as pd


def Pct(a, b):
    return f'{a}/{b} = {100 * a / b:.0f}%' if b else f'{a}/0'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dir', required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--recall', type=float, default=0.95, help='какую долю писем должен сохранить порог CLIP')
    args = parser.parse_args()
    path = lambda name: os.path.join(args.dir, name)

    labels = pd.read_csv(path(f'labels_{args.tag}.csv'), dtype={'quality': 'Int64'})
    labels = labels[labels.letter.isin(['yes', 'no'])]
    with open(path(f'transcripts_{args.tag}.jsonl')) as f:
        vlm = pd.DataFrame([r for r in map(json.loads, f) if r.get('error') is None])
    if 'author' not in vlm:   # старые расшифровки без поля AUTHOR
        vlm['author'] = None
    df = labels.merge(vlm[['photo_id', 'type', 'author', 'readable', 'text', 'seconds', 'hit_limit']].rename(
        columns={'readable': 'vlm_readable'}), on='photo_id')
    if os.path.exists(path('clip_scores.csv')):
        df = df.merge(pd.read_csv(path('clip_scores.csv'))[['photo_id', 'clip_score']], on='photo_id', how='left')
    stats = json.load(open(path('sample_stats.json')))

    letter = df.letter.eq('yes')
    has_text = df.text.fillna('').str.strip().ne('')
    print(f'Размечено фото: {len(df)}')
    print(f'Письма на фото: {Pct(letter.sum(), len(df))} -> из {stats["photos"]:,} фото постов про письма '
          f'~{letter.mean() * stats["photos"]:,.0f}')

    found = df.type.isin(['letter', 'postcard'])
    tp = (found & letter).sum()
    print(f'\nVLM «письмо/открытка»: точность {Pct(tp, found.sum())}, полнота {Pct(tp, letter.sum())}')

    if 'clip_score' in df and df.clip_score.notna().any():
        scores = df.loc[letter, 'clip_score'].dropna()
        threshold = np.quantile(scores, 1 - args.recall) if len(scores) else np.nan
        kept = df.clip_score >= threshold
        print(f'CLIP: порог {threshold:.3f} сохраняет {Pct((kept & letter).sum(), letter.sum())} писем '
              f'и оставляет {Pct(kept.sum(), len(df))} фото -> ~{kept.mean() * stats["photos"]:,.0f} фото на VLM')

    if df.author.notna().any():
        authors = df.loc[found, 'author'].value_counts()
        print('Автор по мнению VLM (среди «письмо/открытка»): ' + ', '.join(f'{k} {v}' for k, v in authors.items()))

    readable = df.loc[letter, 'readable'].value_counts()
    print('\nМожно прочитать (по твоей оценке), среди писем:',
          ', '.join(f'{k} {Pct(readable.get(k, 0), letter.sum())}' for k in ['full', 'partial', 'none']))

    rated = df[has_text & df.quality.notna()]
    print(f'\nРасшифровка (оценено {len(rated)}):',
          ', '.join(f'{q}: {Pct((rated.quality == q).sum(), len(rated))}' for q in [2, 1, 0]))
    for r in ['full', 'partial']:
        part = rated[rated.readable == r]
        if len(part):
            print(f'  текст читается {r}: ' + ', '.join(f'{q}: {Pct((part.quality == q).sum(), len(part))}'
                                                         for q in [2, 1, 0]))
    invented = has_text & (df.readable.eq('none') | ~letter)
    print(f'Модель написала текст там, где он не читается или письма нет: {invented.sum()} фото')
    missed = letter & df.readable.isin(['full', 'partial']) & ~has_text
    print(f'Текст читается, а модель ничего не написала: {missed.sum()} фото')

    print(f'\nСкорость: {df.seconds.mean():.1f} с на фото; упёрлись в предел токенов: {int(df.hit_limit.sum())}')


if __name__ == '__main__':
    main()

"""Выборка фото из постов про письма и открытки солдатам — для пилота расшифровки писем.

Пост считается постом про письма, если в тексте есть «письмо/открытка» рядом со словами «солдат», «боец»,
«участник», «военный», «на фронт», «защитник», «герой» (между ними допускается одно слово: «письма нашим солдатам»).
Из таких постов берутся случайные N постов и в каждом одно случайное фото: фото не повторяют один пост и
покрывают разные школы. Фильтра по виду фото нет — пилот должен показать, какая доля этих фото вообще письма.

С --clip (clip_scores.csv.gz из clip_filter.py) выборка берётся только из фото с оценкой CLIP >= --min-score,
так же по одному фото из N случайных постов; рядом пишется clip_scores.csv для evaluate.py.
С --top вместо случайных берутся N фото с самой высокой оценкой CLIP (--n 0 — все фото выше порога).
--exclude убирает фото уже готовых выборок; --drop-piles (нужен --emb) убирает фото, которые CLIP видит как стопку
писем (clip_filter.PileScores: clip_pile > --pile-max) — на стопках VLM выдумывает текст; убранные пишутся в
piles.csv. --parts K делит выборку на K папок part1..partK (через одну строку, порядок по оценке сохраняется) —
для параллельных задач.

    python rag_tool/letters/sample.py --events /scratch/$USER/final/events.csv.gz \
        --photos /scratch/$USER/photos/photos.csv --out /scratch/$USER/letters/pilot --n 300
    python rag_tool/letters/sample.py --clip /scratch/$USER/letters/clip/clip_scores.csv.gz --min-score 0.076 \
        --out /scratch/$USER/letters/pilot_clip --n 60
    python rag_tool/letters/sample.py --clip /scratch/$USER/letters/clip/clip_scores.csv.gz --min-score 0.076 \
        --top --n 0 --exclude /scratch/$USER/letters/top_500/sample.csv --drop-piles \
        --emb /scratch/$USER/embeddings/metaclip2_h378_full/merged --parts 3 --out /scratch/$USER/letters/rest
"""
import argparse
import json
import os

import pandas as pd

LETTER = (r'(?:письм|открытк)\w*\s+(?:\w+\s+)?'
          r'(?:солдат|бойц|участник|военн|на\s+фронт|защитник|геро)')
KEYS = ['owner_id', 'post_id']


def LetterPosts(events):
    df = pd.read_csv(events, usecols=['id'] + KEYS + ['post_text'])
    text = df.post_text.fillna('').str.lower()
    posts = df.loc[text.str.contains(LETTER, regex=True), ['id'] + KEYS].rename(columns={'id': 'event_id'})
    return posts, len(df)


def PostPhotos(photos, posts):
    # photos.csv ~2,7 GB: читаем кусками и оставляем только фото нужных постов
    cols = KEYS + ['photo_n', 'photo_id', 'url', 'url_604']
    parts = [chunk.merge(posts, on=KEYS) for chunk in pd.read_csv(photos, usecols=cols, chunksize=1_000_000)]
    return pd.concat(parts, ignore_index=True)


def FromClip(path, min_score, n, seed, top=False, exclude=(), emb=None, pile_max=None, out=None):
    # выборка из фото с оценкой CLIP >= min_score: N случайных постов, в каждом одно случайное фото;
    # с top — просто N фото с самой высокой оценкой (из одного поста может быть несколько фото; n=0 — все)
    df = pd.read_csv(path)
    above = df[df.clip_score >= min_score]
    for ex in exclude:
        done = set(pd.read_csv(ex, usecols=['photo_id']).photo_id)
        print(f'{ex}: убрано {above.photo_id.isin(done).sum():,} фото')
        above = above[~above.photo_id.isin(done)]
    if emb:
        from clip_filter import PileScores   # здесь: clip_filter сам импортирует sample
        above = above.assign(clip_pile=PileScores(above.photo_id, emb).to_numpy())
        piles = above.clip_pile > pile_max
        print(f'стопки (clip_pile > {pile_max}): {piles.sum():,} из {len(above):,} фото')
        above[piles].to_csv(os.path.join(out, 'piles.csv'), index=False)
        above = above[~piles]
    posts = above[KEYS].drop_duplicates()
    print(f'фото с оценкой >= {min_score}: {len(above):,} из {len(df):,}; постов: {len(posts):,}')
    if top:
        sample = (above.nlargest(n, 'clip_score') if n else above.sort_values('clip_score', ascending=False))
        sample = sample.reset_index(drop=True)
        stats = {'source': os.path.abspath(path), 'min_score': min_score, 'photos': len(above),
                 'exclude': list(exclude), 'pile_max': pile_max if emb else None,
                 'posts': len(posts), 'n': len(sample), 'top': True,
                 'score_range': [float(sample.clip_score.min()), float(sample.clip_score.max())],
                 'sample_posts': int(len(sample[KEYS].drop_duplicates()))}
        return sample, stats
    chosen = posts.sample(n=n, random_state=seed)
    sample = (above.merge(chosen, on=KEYS)
              .groupby(KEYS, group_keys=False).sample(n=1, random_state=seed)
              .sample(frac=1, random_state=seed)
              .reset_index(drop=True))
    stats = {'source': os.path.abspath(path), 'min_score': min_score, 'photos': len(above),
             'posts': len(posts), 'n': len(sample), 'seed': seed}
    return sample, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--events')
    parser.add_argument('--photos')
    parser.add_argument('--clip', help='clip_scores.csv.gz из clip_filter.py: выборка только из фото выше порога')
    parser.add_argument('--min-score', type=float, default=0.076)
    parser.add_argument('--out', required=True)
    parser.add_argument('--n', type=int, default=300)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--top', action='store_true', help='с --clip: N фото с самой высокой оценкой, а не случайные')
    parser.add_argument('--exclude', nargs='*', default=[], help='с --clip: sample.csv уже обработанных выборок')
    parser.add_argument('--drop-piles', action='store_true', help='с --clip: убрать стопки писем (нужен --emb)')
    parser.add_argument('--emb', help='папка merged/ с векторами MetaCLIP 2 (как в clip_filter.py)')
    parser.add_argument('--pile-max', type=float, default=-0.01, help='стопка, если clip_pile больше')
    parser.add_argument('--parts', type=int, default=1, help='с --clip: разбить на K папок part1..partK')
    args = parser.parse_args()

    path = os.path.join(args.out, 'sample.csv')
    if os.path.exists(path) or os.path.exists(os.path.join(args.out, 'part1', 'sample.csv')):
        print(f'в {args.out} выборка уже есть — не меняется')
        return
    os.makedirs(args.out, exist_ok=True)
    cols = ['n', 'photo_id', 'event_id'] + KEYS + ['photo_n', 'url', 'url_604']

    if args.clip:
        if args.drop_piles and not args.emb:
            parser.error('для --drop-piles нужен --emb')
        sample, stats = FromClip(args.clip, args.min_score, args.n, args.seed, args.top, args.exclude,
                                 args.emb if args.drop_piles else None, args.pile_max, args.out)
        score_cols = ['photo_id', 'clip_letter', 'clip_other', 'clip_score'] + (['clip_pile'] if args.drop_piles else [])
        parts = [(args.out, sample)] if args.parts <= 1 else [
            (os.path.join(args.out, f'part{k + 1}'), sample.iloc[k::args.parts]) for k in range(args.parts)]
        for folder, part in parts:
            os.makedirs(folder, exist_ok=True)
            part = part.reset_index(drop=True)
            part.insert(0, 'n', range(1, len(part) + 1))
            part[cols].to_csv(os.path.join(folder, 'sample.csv'), index=False)
            part[score_cols].to_csv(os.path.join(folder, 'clip_scores.csv'), index=False)
            print(f'выборка: {len(part)} фото -> {folder}/sample.csv')
        with open(os.path.join(args.out, 'sample_stats.json'), 'w') as f:
            json.dump(stats, f, indent=1, ensure_ascii=False)
        return
    if not (args.events and args.photos):
        parser.error('нужны --events и --photos (или --clip)')

    posts, n_events = LetterPosts(args.events)
    photos = PostPhotos(args.photos, posts)
    with_photos = photos[KEYS].drop_duplicates()
    print(f'постов про письма: {len(posts):,} из {n_events:,}; с фото: {len(with_photos):,}; фото: {len(photos):,}')

    chosen = with_photos.sample(n=args.n, random_state=args.seed)
    sample = (photos.merge(chosen, on=KEYS)
              .groupby(KEYS, group_keys=False).sample(n=1, random_state=args.seed)
              .sample(frac=1, random_state=args.seed)   # случайный порядок, а не по пабликам
              .reset_index(drop=True))
    sample.insert(0, 'n', range(1, len(sample) + 1))
    sample[cols].to_csv(path, index=False)
    stats = {'letter_posts': len(posts), 'letter_posts_with_photos': len(with_photos), 'photos': len(photos),
             'events': n_events, 'n': len(sample), 'seed': args.seed, 'pattern': LETTER}
    with open(os.path.join(args.out, 'sample_stats.json'), 'w') as f:
        json.dump(stats, f, indent=1, ensure_ascii=False)
    print(f'выборка: {len(sample)} фото -> {path}')


if __name__ == '__main__':
    main()

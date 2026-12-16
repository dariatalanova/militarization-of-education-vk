"""Выборка фото из постов про письма и открытки солдатам — для пилота расшифровки писем.

Пост считается постом про письма, если в тексте есть «письмо/открытка» рядом со словами «солдат», «боец»,
«участник», «военный», «на фронт», «защитник», «герой» (между ними допускается одно слово: «письма нашим солдатам»).
Из таких постов берутся случайные N постов и в каждом одно случайное фото: фото не повторяют один пост и
покрывают разные школы. Фильтра по виду фото нет — пилот должен показать, какая доля этих фото вообще письма.

    python rag_tool/letters/sample.py --events /scratch/$USER/final/events.csv.gz \
        --photos /scratch/$USER/photos/photos.csv --out /scratch/$USER/letters/pilot --n 300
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--events', required=True)
    parser.add_argument('--photos', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--n', type=int, default=300)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    path = os.path.join(args.out, 'sample.csv')
    if os.path.exists(path):
        print(f'{path} уже есть — выборка не меняется')
        return
    os.makedirs(args.out, exist_ok=True)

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
    sample[['n', 'photo_id', 'event_id'] + KEYS + ['photo_n', 'url', 'url_604']].to_csv(path, index=False)
    stats = {'letter_posts': len(posts), 'letter_posts_with_photos': len(with_photos), 'photos': len(photos),
             'events': n_events, 'n': len(sample), 'seed': args.seed, 'pattern': LETTER}
    with open(os.path.join(args.out, 'sample_stats.json'), 'w') as f:
        json.dump(stats, f, indent=1, ensure_ascii=False)
    print(f'выборка: {len(sample)} фото -> {path}')


if __name__ == '__main__':
    main()

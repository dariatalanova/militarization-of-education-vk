"""Оценка CLIP «на фото письмо с читаемым текстом» для всех фото постов про письма — по готовым векторам.

Все фото уже закодированы MetaCLIP 2 (photo_search/embed_photos.py, merged/embeddings.npy), поэтому фото не
скачиваются: текстовой частью той же модели кодируются описания, и оценка фото — наибольшее сходство с
описаниями писем с текстом минус наибольшее сходство с описаниями «не писем» (дети пишут за партами, групповое
фото с открытками, рисунок без текста, лицевая сторона открытки, печатная благодарность…).

Выход в --out:
  clip_scores.csv.gz  все фото постов про письма: photo_id, event_id, owner_id, post_id, photo_n, url, url_604,
                      clip_letter, clip_other, clip_score; по убыванию clip_score
  clip_stats.json     число фото и распределение оценок
  preview.html        по --per-band фото из полос оценки (верх, квантили) — чтобы выбрать порог на глаз;
                      лица не размыты: страница только для локального просмотра, не публиковать

    python rag_tool/letters/clip_filter.py --events /scratch/$USER/final/events.csv.gz \
        --photos /scratch/$USER/photos/photos.csv --emb /scratch/$USER/embeddings/metaclip2_h378_full/merged \
        --out /scratch/$USER/letters/clip
"""
import argparse
import html
import json
import os

import numpy as np
import pandas as pd
import torch

from sample import KEYS, LetterPosts, PostPhotos

MODEL = 'facebook/metaclip-2-worldwide-huge-378'
LETTER = [
    'a close-up photo of a handwritten letter, the sheet of paper fills the frame',
    "a child's handwritten letter to a soldier, the handwriting is clearly visible",
    'a sheet of lined paper with handwritten text in Russian',
    'the inside of a postcard with a handwritten message',
    'several handwritten letters laid out on a table, the text is visible',
]
OTHER = [
    'children sitting at desks in a classroom and writing',
    'a group photo of children holding postcards',
    'a child holding a drawing',
    "a child's drawing of tanks and soldiers without text",
    'the front of a greeting postcard with a picture',
    'a printed letter of thanks or a certificate',
    'boxes and bags with humanitarian aid',
    'a poster or a stand on a wall',
    'people at a school event',
]
# стопки: фото, которое больше похоже на много писем сразу, чем на одно письмо (sample.py --drop-piles).
# На стопках VLM выдумывает «типовые» письма; проверено глазами на top_500 и на остальных фото >= 0.076
PILE = [
    'several handwritten letters laid out on a table, the text is visible',
    'a pile of many handwritten letters and postcards',
    'many letters and postcards spread out on a table, photographed from above',
    'a collage of many small handwritten letters',
]
SINGLE = LETTER[:4]
# полосы для preview.html: (название, доля сверху от, до)
BANDS = [('верх 1%', 0, .01), ('1–3%', .01, .03), ('3–5%', .03, .05), ('5–10%', .05, .10),
         ('10–20%', .10, .20), ('20–40%', .20, .40), ('случайные из остальных', .40, 1)]


@torch.no_grad()
def TextVectors(texts):
    from transformers import AutoTokenizer, MetaClip2Model
    model = MetaClip2Model.from_pretrained(MODEL, dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    # как в embed_photos.py / sanity_check.py: padding до 77 токенов, L2-нормировка
    tokens = tokenizer(texts, padding='max_length', truncation=True, max_length=77, return_tensors='pt')
    feats = model.get_text_features(**tokens)
    if not torch.is_tensor(feats):   # в новых transformers возвращается объект
        feats = feats.pooler_output
    return torch.nn.functional.normalize(feats.float(), dim=-1).numpy()


def Scores(emb, rows, text, chunk=200_000):
    # rows — номера строк в embeddings.npy; читаем по порядку строк, чтобы не прыгать по файлу
    order = np.argsort(rows)
    sims = np.empty((len(rows), text.shape[0]), dtype=np.float32)
    for i in range(0, len(rows), chunk):
        idx = order[i:i + chunk]
        sims[idx] = emb[rows[idx]].astype(np.float32) @ text.T
    return sims


def PileScores(photo_ids, emb_dir):
    # clip_pile = наибольшее сходство с описаниями стопок минус наибольшее сходство с описаниями одного письма;
    # > 0 — CLIP видит скорее стопку. Возвращает Series по photo_id (фото без векторов — NaN)
    index = pd.read_csv(os.path.join(emb_dir, 'photos.csv'), usecols=['row', 'photo_id'])
    df = pd.DataFrame({'photo_id': list(photo_ids)}).merge(index, on='photo_id')
    emb = np.load(os.path.join(emb_dir, 'embeddings.npy'), mmap_mode='r')
    sims = Scores(emb, df.row.to_numpy(), TextVectors(PILE + SINGLE))
    df['clip_pile'] = (sims[:, :len(PILE)].max(1) - sims[:, len(PILE):].max(1)).round(4)
    return df.set_index('photo_id').clip_pile.reindex(list(photo_ids))


def Preview(df, path, per_band, seed):
    parts = ['<html><head><meta charset="utf-8"><title>CLIP: письма</title><style>'
             'body{font-family:sans-serif;margin:16px} .g{display:flex;flex-wrap:wrap;gap:6px}'
             '.c{width:220px;font-size:12px} img{width:220px;height:220px;object-fit:contain;background:#eee}'
             '</style></head><body><h1>Фото постов про письма по оценке CLIP</h1>'
             '<p>Только для локального просмотра: лица не размыты.</p>']
    n = len(df)
    for name, lo, hi in BANDS:
        band = df.iloc[int(lo * n):int(hi * n)]
        if band.empty:
            continue
        shown = band.sample(n=min(per_band, len(band)), random_state=seed).sort_values('clip_score', ascending=False)
        parts.append(f'<h2>{name}: {len(band):,} фото, clip_score {band.clip_score.min():.3f}…'
                     f'{band.clip_score.max():.3f}</h2><div class="g">')
        for r in shown.itertuples():
            url = html.escape(r.url_604 if isinstance(r.url_604, str) else r.url)
            parts.append(f'<div class="c"><a href="{html.escape(r.url)}" target="_blank"><img loading="lazy" '
                         f'src="{url}"></a><br>{r.clip_score:.3f} · {html.escape(r.photo_id)}</div>')
        parts.append('</div>')
    parts.append('</body></html>')
    with open(path, 'w') as f:
        f.write('\n'.join(parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--events', required=True)
    parser.add_argument('--photos', required=True, help='photos.csv со ссылками (data/photos/photos.csv)')
    parser.add_argument('--emb', required=True, help='папка merged/: embeddings.npy и photos.csv')
    parser.add_argument('--out', required=True)
    parser.add_argument('--per-band', type=int, default=40)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    posts, _ = LetterPosts(args.events)
    photos = PostPhotos(args.photos, posts)
    index = pd.read_csv(os.path.join(args.emb, 'photos.csv'), usecols=['row', 'photo_id'])
    df = photos.merge(index, on='photo_id')
    print(f'постов про письма: {len(posts):,}; фото: {len(photos):,}; из них с векторами: {len(df):,}')

    text = TextVectors(LETTER + OTHER)
    emb = np.load(os.path.join(args.emb, 'embeddings.npy'), mmap_mode='r')
    sims = Scores(emb, df.row.to_numpy(), text)
    df['clip_letter'] = sims[:, :len(LETTER)].max(1).round(4)
    df['clip_other'] = sims[:, len(LETTER):].max(1).round(4)
    df['clip_score'] = (df.clip_letter - df.clip_other).round(4)
    df = df.sort_values('clip_score', ascending=False).reset_index(drop=True)

    cols = ['photo_id', 'event_id'] + KEYS + ['photo_n', 'url', 'url_604', 'clip_letter', 'clip_other', 'clip_score']
    df[cols].to_csv(os.path.join(args.out, 'clip_scores.csv.gz'), index=False)
    q = df.clip_score.quantile([.5, .8, .9, .95, .97, .99]).round(4)
    stats = {'letter_posts': len(posts), 'photos': len(photos), 'photos_scored': len(df),
             'posts_scored': int(df[KEYS].drop_duplicates().shape[0]),
             'score_above_0': int((df.clip_score > 0).sum()),
             'quantiles': {f'{k:.2f}': float(v) for k, v in q.items()}, 'letter': LETTER, 'other': OTHER}
    with open(os.path.join(args.out, 'clip_stats.json'), 'w') as f:
        json.dump(stats, f, indent=1, ensure_ascii=False)
    Preview(df, os.path.join(args.out, 'preview.html'), args.per_band, args.seed)
    print(json.dumps({k: v for k, v in stats.items() if k not in ('letter', 'other')}, indent=1))


if __name__ == '__main__':
    main()

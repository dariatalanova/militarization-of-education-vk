"""Оценка CLIP «на фото письмо» для фото выборки — чтобы в полном прогоне отсеять заведомо не письма до VLM.

Модель — та же MetaCLIP 2, которой закодированы все фото в базе (photo_search/embed_photos.py), и фото берутся
по тем же ссылкам url_604: тогда порог, выбранный на пилоте, подходит к векторам из базы. Оценка фото —
наибольшее косинусное сходство с описаниями писем минус наибольшее сходство с описаниями «не писем»
(дети за партами, групповое фото и т. п.): так отделяются фото, где письма есть, но они не главное.

    python rag_tool/letters/clip_score.py --sample /scratch/$USER/letters/pilot/sample.csv \
        --out /scratch/$USER/letters/pilot/clip_scores.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from photos import FetchAll

MODEL = 'facebook/metaclip-2-worldwide-huge-378'
LETTER = [
    'a handwritten letter on a sheet of paper',
    "a child's handwritten letter to a soldier",
    'a handwritten postcard with a drawing',
    'a sheet of paper with handwritten text in Russian',
    'many handwritten letters and postcards laid out on a table',
]
OTHER = [
    'children sitting at desks in a classroom',
    'a group photo of children with a teacher',
    'children holding papers and posing for a photo',
    'boxes and bags with humanitarian aid',
    'a poster or a stand on a wall',
]


def Normalize(feats):
    if not torch.is_tensor(feats):   # в новых transformers возвращается объект
        feats = feats.pooler_output
    return torch.nn.functional.normalize(feats.float(), dim=-1)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sample', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--batch', type=int, default=32)
    args = parser.parse_args()
    if os.path.exists(args.out):
        print(f'{args.out} уже есть')
        return

    from transformers import AutoImageProcessor, AutoTokenizer, MetaClip2Model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float16 if device == 'cuda' else torch.float32
    model = MetaClip2Model.from_pretrained(MODEL, dtype=dtype).to(device).eval()
    processor = AutoImageProcessor.from_pretrained(MODEL)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    tokens = tokenizer(LETTER + OTHER, padding='max_length', truncation=True, max_length=77,
                       return_tensors='pt').to(device)
    text = Normalize(model.get_text_features(**tokens))

    sample = pd.read_csv(args.sample)
    fetched = FetchAll(sample, ['url_604', 'url'])
    rows = []
    for i in range(0, len(sample), args.batch):
        part = fetched[i:i + args.batch]
        images = [image for image, _ in part if image is not None]
        sims = []
        if images:
            px = processor(images=images, return_tensors='pt')['pixel_values'].to(device, dtype)
            sims = iter((Normalize(model.get_image_features(pixel_values=px)) @ text.T).cpu().numpy())
        for (image, error), row in zip(part, sample.iloc[i:i + args.batch].itertuples()):
            if image is None:
                rows.append({'photo_id': row.photo_id, 'error': error})
                continue
            s = next(sims)
            letter, other = s[:len(LETTER)].max(), s[len(LETTER):].max()
            rows.append({'photo_id': row.photo_id, 'clip_letter': round(float(letter), 4),
                         'clip_other': round(float(other), 4), 'clip_score': round(float(letter - other), 4),
                         'error': None})
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    ok = out.clip_score.notna() if 'clip_score' in out else pd.Series(False, index=out.index)
    print(f'оценено {ok.sum()} из {len(out)} фото; clip_score > 0: {(out.loc[ok, "clip_score"] > 0).sum()}')


if __name__ == '__main__':
    main()

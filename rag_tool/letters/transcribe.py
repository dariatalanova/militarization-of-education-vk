"""Расшифровка писем и открыток солдатам на фото: VLM определяет, что на фото, и переписывает текст писем.

Для каждого фото модель отвечает тремя полями:
    TYPE      letter (главное на фото — письмо с текстом), postcard (открытка или рисунок с надписью),
              drawing (рисунок без читаемого послания), people (люди; письма мелко или не видны), other
    READABLE  full / partial / none — можно ли прочитать текст писем на фото
    TEXT      текст писем как написано, без исправления орфографии; неразборчивое — [...];
              несколько писем разделены строкой ---
Формат ответа — поля с метками, а не JSON: в JSON модель должна экранировать переносы строк, и длинная
расшифровка чаще ломалась бы.

Фото скачиваются в полном размере (url, запасная — url_604: почерк на 604 px не прочитать) и уменьшаются до
--max-side по длинной стороне. Результат дописывается в JSONL по мере работы; при повторном запуске готовые фото
пропускаются.

    python rag_tool/letters/transcribe.py --sample /scratch/$USER/letters/pilot/sample.csv \
        --out /scratch/$USER/letters/pilot/transcripts_qwen3vl8b.jsonl --model Qwen/Qwen3-VL-8B-Instruct
"""
import argparse
import json
import os
import re
import time

import pandas as pd
import torch

from photos import FetchAll

MODEL = 'Qwen/Qwen3-VL-8B-Instruct'
TYPES = ('letter', 'postcard', 'drawing', 'people', 'other')
READABLE = ('full', 'partial', 'none')

SYSTEM = """You read photos from VK posts of Russian schools and kindergartens about letters and postcards \
that children write to soldiers. The letters are usually handwritten in Russian by children."""

PROMPT = """Look at the photo and answer in exactly this format:

TYPE: one of letter, postcard, drawing, people, other
READABLE: one of full, partial, none
TEXT:
<the text>

TYPE: letter = a letter with text is the main object of the photo; postcard = a postcard or a drawing with a \
written message; drawing = a drawing without a readable message; people = people are the main object, letters \
are small or not visible; other = anything else.
READABLE: can the text of the letters or postcards in the photo be read: full, partial or none.
TEXT: copy the text of the letters and postcards exactly as written, in the original language, line by line. \
Do not correct spelling, do not translate, do not add or guess words: write [...] for every illegible part. \
If there are several letters, separate them with a line ---. Leave TEXT empty if nothing can be read."""


def Parse(answer):
    # ответ модели -> {'type', 'readable', 'text'}; поле, которое не нашлось, — None
    def Field(name, allowed):
        m = re.search(rf'^\s*{name}\s*:\s*([a-z]+)', answer, re.I | re.M)
        value = m.group(1).lower() if m else None
        return value if value in allowed else None
    m = re.search(r'^\s*TEXT\s*:[ \t]*\n?(.*)', answer, re.I | re.M | re.S)
    text = m.group(1).strip() if m else None
    return {'type': Field('TYPE', TYPES), 'readable': Field('READABLE', READABLE), 'text': text}


def Done(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {json.loads(line)['photo_id'] for line in f if line.strip()}


def Load(name):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16, device_map='cuda').eval()
    processor = AutoProcessor.from_pretrained(name)
    processor.tokenizer.padding_side = 'left'   # для генерации пачкой
    return model, processor


@torch.no_grad()
def Generate(model, processor, images, max_new_tokens):
    messages = [[{'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM}]},
                 {'role': 'user', 'content': [{'type': 'image', 'image': image}, {'type': 'text', 'text': PROMPT}]}]
                for image in images]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                                           return_tensors='pt', padding=True).to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new = out[:, inputs['input_ids'].shape[1]:]
    pad = processor.tokenizer.pad_token_id
    lengths = [int((row != pad).sum()) for row in new]
    return processor.batch_decode(new, skip_special_tokens=True), lengths


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sample', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--chunk', type=int, default=64, help='сколько фото скачивать за раз')
    parser.add_argument('--max-side', type=int, default=1600)
    parser.add_argument('--max-new-tokens', type=int, default=1536)
    args = parser.parse_args()

    sample = pd.read_csv(args.sample)
    todo = sample[~sample.photo_id.isin(Done(args.out))]
    print(f'фото: {len(sample)}, осталось: {len(todo)}', flush=True)
    if todo.empty:
        return
    model, processor = Load(args.model)
    start, n_done = time.time(), 0

    with open(args.out, 'a') as out:
        for c in range(0, len(todo), args.chunk):
            chunk = todo.iloc[c:c + args.chunk]
            fetched = FetchAll(chunk, ['url', 'url_604'])
            for image, _ in fetched:
                if image is not None:
                    image.thumbnail((args.max_side, args.max_side))
            ready = [(row, image) for row, (image, _) in zip(chunk.itertuples(), fetched) if image is not None]
            for row, (image, error) in zip(chunk.itertuples(), fetched):
                if image is None:
                    out.write(json.dumps({'photo_id': row.photo_id, 'error': error}, ensure_ascii=False) + '\n')
            for b in range(0, len(ready), args.batch):
                batch = ready[b:b + args.batch]
                t = time.time()
                answers, lengths = Generate(model, processor, [image for _, image in batch], args.max_new_tokens)
                seconds = (time.time() - t) / len(batch)
                for (row, image), answer, length in zip(batch, answers, lengths):
                    record = {'photo_id': row.photo_id, 'model': args.model, 'size': list(image.size),
                              **Parse(answer), 'raw': answer, 'tokens': length,
                              'hit_limit': length >= args.max_new_tokens, 'seconds': round(seconds, 2),
                              'error': None}
                    out.write(json.dumps(record, ensure_ascii=False) + '\n')
                out.flush()
                n_done += len(batch)
            rate = (time.time() - start) / max(n_done, 1)
            print(f'{c + len(chunk)}/{len(todo)} фото, {rate:.1f} с на фото', flush=True)


if __name__ == '__main__':
    main()

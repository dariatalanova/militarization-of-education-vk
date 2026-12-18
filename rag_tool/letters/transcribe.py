"""Расшифровка писем и открыток солдатам на фото: VLM определяет, что на фото, и переписывает текст писем.

Для каждого фото модель отвечает четырьмя полями:
    TYPE      letter (главное на фото — письмо с текстом), postcard (открытка или рисунок с надписью),
              drawing (рисунок без читаемого послания), people (люди; письма мелко или не видны), other
    AUTHOR    child / adult / soldier / unknown — кто написал письмо; soldier — ответное письмо солдата
    READABLE  full / partial / none — можно ли прочитать текст писем на фото
    TEXT      текст писем как написано, без исправления орфографии; неразборчивое — [...];
              несколько писем разделены строкой ---
Формат ответа — поля с метками, а не JSON: в JSON модель должна экранировать переносы строк, и длинная
расшифровка чаще ломалась бы.

Режим --prompt fragments (против выдумок): вместо всего текста модель выписывает только фрагменты, которые читает
уверенно, по одному в строке; потом verify.py оставляет куски, совпавшие в двух независимых прочтениях (всё фото и
его половины, --view top / bottom). Полнота не нужна, главное — не выдумывать: на неразборчивом почерке модель
дописывала правдоподобную середину письма («…например, Кавказ») вместо настоящей («…победили Наполеона, Гитлера…»).

Фото скачиваются в полном размере (url, запасная — url_604: почерк на 604 px не прочитать) и уменьшаются до
--max-side по длинной стороне; с --upscale маленькие фото и половины увеличиваются до него же (больше визуальных
токенов: у фото 604 px их ~270 против ~1800 у 1600 px). Результат дописывается в JSONL по мере работы; при повторном запуске готовые фото
пропускаются.

    python rag_tool/letters/transcribe.py --sample /scratch/$USER/letters/pilot/sample.csv \
        --out /scratch/$USER/letters/pilot/transcripts_qwen3vl8b.jsonl --model Qwen/Qwen3-VL-8B-Instruct
    python rag_tool/letters/transcribe.py --sample ... --out .../transcripts_TAG_{view}.jsonl --prompt fragments \\
        --view full,top,bottom --upscale
"""
import argparse
import json
import os
import re
import time

import pandas as pd
import torch

from PIL import Image

from photos import FetchAll

MODEL = 'Qwen/Qwen3-VL-8B-Instruct'
TYPES = ('letter', 'postcard', 'drawing', 'people', 'other')
READABLE = ('full', 'partial', 'none')
AUTHORS = ('child', 'adult', 'soldier', 'unknown')
VIEWS = ('full', 'top', 'bottom')
OVERLAP = 0.2   # половины перекрываются на 20% высоты, чтобы строка на границе целиком попала хотя бы в одну

SYSTEM = """You read photos from VK posts of Russian schools and kindergartens about letters and postcards \
that children write to soldiers. The letters are usually handwritten in Russian by children; sometimes \
a post shows a reply that a soldier wrote back."""

PROMPT = """Look at the photo and answer in exactly this format:

TYPE: one of letter, postcard, drawing, people, other
AUTHOR: one of child, adult, soldier, unknown
READABLE: one of full, partial, none
TEXT:
<the text>

TYPE: letter = a letter with text is the main object of the photo; postcard = a postcard or a drawing with a \
written message; drawing = a drawing without a readable message; people = people are the main object, letters \
are small or not visible; other = anything else.
AUTHOR: who wrote the letter, judging by its text: child = a pupil or a child; adult = a teacher, a parent or \
another adult; soldier = a soldier writing back (a reply from the front); unknown = cannot tell or no letter.
READABLE: can the text of the letters or postcards in the photo be read: full, partial or none.
TEXT: copy only the text you can actually see in the photo, exactly as written, in the original language, line by line. \
Do not correct spelling, do not translate, do not add or guess words: write [...] for every illegible part. \
If there are several letters, separate them with a line ---. Leave TEXT empty if nothing can be read."""

# режим фрагментов: те же поля, но в TEXT только уверенно прочитанные куски, без восстановления письма целиком
PROMPT_FRAGMENTS = PROMPT.split('TEXT: copy')[0] + """TEXT: write out only fragments of the handwritten or printed text that you can read with certainty, exactly as written (original language and spelling), one fragment per line. A fragment is a word sequence of at least 3 words that you read letter by letter in the photo. Never complete, reconstruct or guess a sentence; never write what such a letter usually says. Skip every word you are not sure of: then start a new fragment after it. Do not write [...]. Few fragments are fine; leave TEXT empty if nothing can be read with certainty."""
PROMPTS = {'full': PROMPT, 'fragments': PROMPT_FRAGMENTS}


def Parse(answer):
    # ответ модели -> {'type', 'author', 'readable', 'text'}; поле, которое не нашлось, — None
    def Field(name, allowed):
        m = re.search(rf'^\s*{name}\s*:\s*([a-z]+)', answer, re.I | re.M)
        value = m.group(1).lower() if m else None
        return value if value in allowed else None
    m = re.search(r'^\s*TEXT\s*:[ \t]*\n?(.*)', answer, re.I | re.M | re.S)
    text = m.group(1).strip() if m else None
    return {'type': Field('TYPE', TYPES), 'author': Field('AUTHOR', AUTHORS), 'readable': Field('READABLE', READABLE), 'text': text}


def Done(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {json.loads(line)['photo_id'] for line in f if line.strip()}


LOOP_COPIES = 4    # строка ответа повторилась столько раз (или кусок до 10 слов подряд в конце) — модель зациклилась
LOOP_EVERY = 16    # проверять каждые столько токенов


def Looping(text):
    # зациклился ли ответ: «Я жду тебя.» строкой 4 раза или «магазин, магазин, магазин, магазин» в конце
    lines = [re.sub(r'[^\w ]', '', line).strip().lower() for line in text.splitlines()]
    counts = {}
    for line in lines:
        if line:
            counts[line] = counts.get(line, 0) + 1
            if counts[line] >= LOOP_COPIES:
                return True
    words = re.findall(r'\w+', text.lower())
    for unit in range(1, 11):
        tail = words[-unit * LOOP_COPIES:]
        if len(tail) == unit * LOOP_COPIES and all(tail[k] == tail[k % unit] for k in range(len(tail))):
            return True
    return False


def LoopStop(tokenizer, prompt_length):
    # критерий остановки generate: зациклившийся ответ в пачке заканчивается сразу, а не на лимите токенов —
    # пачка ждёт самый длинный ответ, так что одна петля тормозила все четыре фото
    from transformers import StoppingCriteria

    class Stop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
            if (input_ids.shape[1] - prompt_length) % LOOP_EVERY:
                return done
            texts = tokenizer.batch_decode(input_ids[:, prompt_length:], skip_special_tokens=True)
            for i, text in enumerate(texts):
                done[i] = Looping(text.split('TEXT:', 1)[-1])
            return done
    return Stop()


def Load(name):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    # device_map auto: 32B (~66 ГБ) делится на две GPU по 40 ГБ, 8B целиком встаёт на одну
    model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16, device_map='auto').eval()
    processor = AutoProcessor.from_pretrained(name)
    processor.tokenizer.padding_side = 'left'   # для генерации пачкой
    return model, processor


@torch.no_grad()
def Generate(model, processor, images, max_new_tokens, repetition_penalty, prompt=PROMPT):
    messages = [[{'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM}]},
                 {'role': 'user', 'content': [{'type': 'image', 'image': image}, {'type': 'text', 'text': prompt}]}]
                for image in images]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                                           return_tensors='pt', padding=True).to(model.device)
    # жадная генерация без штрафа зацикливалась: на открытках модель повторяла один текст до лимита токенов
    prompt_length = inputs['input_ids'].shape[1]
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                         repetition_penalty=repetition_penalty,
                         stopping_criteria=[LoopStop(processor.tokenizer, prompt_length)])
    new = out[:, inputs['input_ids'].shape[1]:]
    pad = processor.tokenizer.pad_token_id
    lengths = [int((row != pad).sum()) for row in new]
    return processor.batch_decode(new, skip_special_tokens=True), lengths


def View(image, view, max_side, upscale):
    # вырезать половину фото (top / bottom, с перекрытием) и привести к max_side по длинной стороне
    w, h = image.size
    if view == 'top':
        image = image.crop((0, 0, w, round(h * (0.5 + OVERLAP / 2))))
    elif view == 'bottom':
        image = image.crop((0, round(h * (0.5 - OVERLAP / 2)), w, h))
    scale = max_side / max(image.size)
    if scale < 1 or (upscale and scale > 1):
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sample', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--chunk', type=int, default=64, help='сколько фото скачивать за раз')
    parser.add_argument('--max-side', type=int, default=1600)
    parser.add_argument('--max-new-tokens', type=int, default=768,
                        help='в пилоте ответы без зацикливания были не длиннее 536 токенов')
    parser.add_argument('--repetition-penalty', type=float, default=1.05)
    parser.add_argument('--prompt', choices=PROMPTS, default='full', help='fragments — только уверенно прочитанные куски')
    parser.add_argument('--view', default='full',
                        help='full (всё фото), top / bottom (половины) или несколько через запятую: full,top,bottom; '
                             'тогда в --out должно быть {view}, и каждая порция фото проходит все прочтения сразу')
    parser.add_argument('--upscale', action='store_true', help='увеличивать фото меньше --max-side')
    args = parser.parse_args()
    views = args.view.split(',')
    assert all(v in VIEWS for v in views), f'--view: {VIEWS}'
    assert len(views) == 1 or '{view}' in args.out, 'для нескольких --view в --out нужно {view}'
    paths = {v: args.out.format(view=v) for v in views}

    sample = pd.read_csv(args.sample)
    done = set.intersection(*(Done(path) for path in paths.values()))
    todo = sample[~sample.photo_id.isin(done)]
    print(f'фото: {len(sample)}, осталось: {len(todo)}, прочтения: {views}', flush=True)
    if todo.empty:
        return
    model, processor = Load(args.model)
    start, n_done = time.time(), 0
    outs = {v: open(path, 'a') for v, path in paths.items()}

    for c in range(0, len(todo), args.chunk):
        chunk = todo.iloc[c:c + args.chunk]
        fetched = FetchAll(chunk, ['url', 'url_604'])
        for view, out in outs.items():
            have = Done(paths[view])   # при повторном запуске одно прочтение могло быть готово, другое нет
            rows = [(row, image) for row, (image, _) in zip(chunk.itertuples(), fetched) if row.photo_id not in have]
            for row, (image, error) in zip(chunk.itertuples(), fetched):
                if image is None and row.photo_id not in have:
                    out.write(json.dumps({'photo_id': row.photo_id, 'error': error}, ensure_ascii=False) + '\n')
            ready = [(row, View(image, view, args.max_side, args.upscale)) for row, image in rows if image is not None]
            for b in range(0, len(ready), args.batch):
                batch = ready[b:b + args.batch]
                t = time.time()
                answers, lengths = Generate(model, processor, [image for _, image in batch], args.max_new_tokens,
                                             args.repetition_penalty, PROMPTS[args.prompt])
                seconds = (time.time() - t) / len(batch)
                for (row, image), answer, length in zip(batch, answers, lengths):
                    record = {'photo_id': row.photo_id, 'model': args.model, 'repetition_penalty': args.repetition_penalty,
                              'prompt': args.prompt, 'view': view, 'upscale': args.upscale,
                              'size': list(image.size),
                              **Parse(answer), 'raw': answer, 'tokens': length,
                              'hit_limit': length >= args.max_new_tokens,
                              'loop_stopped': Looping((Parse(answer)['text'] or '')), 'seconds': round(seconds, 2),
                              'error': None}
                    out.write(json.dumps(record, ensure_ascii=False) + '\n')
                out.flush()
            out.flush()
        n_done += len(chunk)
        rate = (time.time() - start) / max(n_done, 1)
        print(f'{c + len(chunk)}/{len(todo)} фото, {rate:.1f} с на фото (все прочтения)', flush=True)
    for out in outs.values():
        out.close()


if __name__ == '__main__':
    main()

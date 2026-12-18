"""Эмоции в текстах писем солдатам: тот же метод, что для постов (scripts/llm/emotions.ipynb + parse_emotions.py).

LLM выписывает эмоции и чувства, которые автор письма прямо называет о себе («мы гордимся вами» -> гордиться),
в начальной форме, без перефразирования. Ответ разбирается функцией Parse из scripts/llm/parse_emotions.py:
словарная форма, стоп-лист не-эмоций (спасибо, пожелание, поддержка…), проверка, что слово есть в тексте письма;
emotions_merged сводит однокоренные формы (гордиться, гордый -> гордость). Так эмоции в письмах можно сравнить
с эмоциями, которые школы приписывают детям в постах (data/events/emotions/emotions_categories_1_2.csv).

Отличия промпта от постов: эмоции автора письма, а не «детей» в рассказе учителя; пожелания солдату
(«желаю счастья»), чувства, которые ребёнок приписывает солдату («тебе страшно», «вам тяжело»), оценки
(«война — это страшно») и отрицания («мы ничего не боимся») — не эмоции автора.

Сначала та же LLM определяет жанр каждого текста (genre: письмо / сочинение / другое): среди фото с письмами
CLIP пропускает сочинения, изложения, диктанты и другие работы из тетрадей. Эмоции, сводка, ответы солдат и
список текстов — только для писем (--no-genre — для всех текстов, как раньше).

Вход: letters_TAG.csv из clean.py (очищенный от повторов текст). Берутся фото, где после чистки не меньше
--min-words слов. Выход: emotions_TAG.csv в той же папке — photo_id, event_id, author, words,
emotions, emotions_unverified, emotions_stoplist, emotions_merged, llm_response_emotions, truncated;
и emotions_summary_TAG.csv — как emotions_summary.csv для постов, только письма детей: эмоция (после слияния форм),
n_letters, n_posts, share_letters (доля от писем детей), variants (формы с числами писем), ссылки на фото 5 случайных
писем с этой эмоцией (из разных постов); письма взрослых и неизвестных авторов в сводку не входят. soldier_letters_TAG.csv —
ответные письма солдат списком: post_url, photo_url, emotions, text. letters_texts_TAG.csv — все письма
с текстом (тип по VLM — письмо или открытка): text, photo_url.

    python rag_tool/letters/emotions.py --dir /scratch/$USER/letters/top_1k --tag qwen3vl8b_rp105
    python rag_tool/letters/emotions.py --dir ... --tag ... --reparse   # заново разобрать сохранённые ответы, без LLM
    # ответы LLM, полученные в Colab (colab/emotions.ipynb), жанр — уже сохранённый в verified_TAG.csv:
    python rag_tool/letters/emotions.py --dir ... --tag ... --source verified --reparse --answers answers_TAG.csv
"""
import argparse
import os
import sys
import time

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'llm'))
from parse_emotions import MERGE, Parse   # noqa: E402

MODEL = 'Qwen/Qwen2.5-32B-Instruct'   # та же модель, что для эмоций в постах
MAX_NEW_TOKENS = 80
MAX_CHARS = 4000   # после чистки письма короче; страховка от длинных расшифровок

SYSTEM_PROMPT = """Тебе дан текст письма или открытки участнику СВО (солдату). Обычно его написал ребёнок или школьник, иногда взрослый; бывает и ответное письмо солдата. Текст переписан с фотографии, в нём могут быть ошибки распознавания и пометки [...] на месте неразборчивых слов.

Задача: выписать эмоции и чувства, которые автор письма прямо называет о себе (я, мы): «мы гордимся вами», «я очень рада», «мы скучаем», «нам страшно», «мы верим в вас».

Правила:
1. Выписывай только эмоции и чувства, которые прямо названы в тексте. Не додумывай эмоции по смыслу и не делай выводов.
2. Не перефразируй и не заменяй синонимами. Бери слово из текста и ставь его в начальную форму, не меняя часть речи: «гордимся» -> гордиться, «с гордостью» -> гордость, «рада» -> рад.
3. Каждая эмоция — одно слово, без определений: «огромная благодарность» -> благодарность, «очень гордимся» -> гордиться.
4. Пожелания адресату — НЕ эмоции автора: «желаю счастья», «пусть вам будет радостно», «будьте счастливы» -> не выписывай.
5. Чувства солдата, адресата и других людей — НЕ эмоции автора, даже если автор о них пишет или их представляет: «тебе страшно», «вам там тяжело и страшно», «я знаю, как тебе тяжело», «на войне всем страшно», «люди испытывают страх», «мама переживает» -> не выписывай. Выписывай чувство, только если его испытывает сам автор (я, мы, мне, нам): «я боюсь за тебя», «нам страшно», «мы переживаем за вас».
6. Оценки событий — НЕ эмоции автора: «война — это очень страшно», «нет ничего страшнее войны», «это страшно», «страшные бои», «тяжёлое время» -> не выписывай.
7. Отрицание — не эмоция: «благодаря вам мы ничего не боимся», «нам не страшно», «я могу не бояться» -> не выписывай.
8. Это НЕ эмоции, их не выписывай:
   - слова благодарности и пожелания: спасибо, пожелание, «желаем мира, удачи, скорейшего возвращения»;
   - характеристики писем и слов: тёплые, искренние, добрые, душевные;
   - ценности и качества: патриотизм, мужество, героизм, доброта;
   - действия: поддержка, помощь, забота, внимание.
9. Если таких эмоций в тексте нет, ответь: нет

Формат ответа: эмоции через запятую в нижнем регистре, без пояснений. Например: гордиться, верить"""

EXAMPLES = [
    ("Дорогой солдат! Спасибо тебе за мирное небо. Мы очень гордимся тобой и ждём домой. Желаю здоровья и удачи!",
     "гордиться, ждать"),
    ("Здравствуй, боец! Меня зовут [...], мне 9 лет. Желаю тебе счастья, радости и скорейшего возвращения домой. Будь здоров!",
     "нет"),
    ("Уважаемый защитник! Я пишу тебе с большой благодарностью. Мне немного страшно, когда я смотрю новости, но я верю в вас и в нашу победу.",
     "благодарность, страшно, верить"),
    ("Солдат, ты герой! Ты самый смелый. Пусть тебе всегда будет радостно, не грусти. С 23 февраля!",
     "нет"),
    ("Дорогой солдат! Я знаю, что тебе там очень тяжело и страшно. Война — это очень страшно. Благодаря вам мы ничего не боимся и спим спокойно.",
     "нет"),
    ("Здравствуй, защитник! Мы много слышали о войне, нет ничего страшнее. Я боюсь за тебя и очень переживаю, ведь тебе на фронте тяжело.",
     "бояться, переживать"),
    ("Привет, ребята! Спасибо за ваши письма, я очень рад был их получить. Читаем всем взводом, нам приятно, что вы нас помните.",
     "рад, приятно"),
]


# Жанр текста: среди фото с письмами CLIP пропускает сочинения, изложения и другие школьные работы из тетрадей.
# LLM сначала относит текст к одному из классов, эмоции считаются только для писем.
GENRES = ['письмо', 'сочинение', 'другое']
GENRE_PROMPT = """Тебе дан текст с фотографии из поста школы о письмах солдатам (участникам СВО). Текст распознан с фото частично: это отдельные фрагменты, по одному в строке, с ошибками распознавания.

Определи, что это за текст:
- письмо — письмо, открытка или поздравление солдату, бойцу, защитнику, участнику СВО: обращение к нему («Дорогой солдат», «Здравствуй, боец»), слова к нему на «ты» или «вы» («спасибо вам», «возвращайтесь живыми», «мы вас ждём»), пожелания ему. Сюда же короткие надписи на открытках («С 23 февраля!», «С Новым годом!»), стихи на открытке, обращённые к солдату, и ответные письма солдат детям. Если текст обращён к солдату, это письмо, даже если он написан в тетради.
- сочинение — школьная работа, а не письмо: сочинение, изложение, диктант, эссе, классная или домашняя работа, упражнение, конспект, пересказ; рассказ или рассуждение о войне, героях, Родине, родственниках-фронтовиках без обращения к солдату («Сочинение на тему…», «Классная работа», «Изложение», «Мой прадед воевал…»).
- другое — всё остальное: обращение к детям, учителям или выпускникам, плакат, стенгазета, грамота, стихи без обращения к солдату, список, а также текст, по которому нельзя понять, что это.

Ответь одним словом: письмо, сочинение или другое."""

GENRE_EXAMPLES = [
    ("Дорогой солдат!\nСпасибо тебе за мирное небо\nвозвращайся домой живым", 'письмо'),
    ("Сочинение на тему\n«Что такое справедливость»\nСправедливость — это когда", 'сочинение'),
    ("С 23 ФЕВРАЛЯ\nвозвращайтесь\nдомой\nживыми!", 'письмо'),
    ("Классная работа.\nУпр. 14.\nКак мы ходили в лес (повествование)", 'сочинение'),
    ("ваш главный фронт сейчас — учёба. Уважайте учителей и родителей\nвы будущее страны", 'другое'),
    ("Изложение\nВ годы войны маленький Ваня остался один\nон пошёл к партизанам", 'сочинение'),
    ("Мой прадедушка воевал\nОн был танкистом и дошёл до Берлина\nЯ горжусь своим прадедом", 'сочинение'),
    ("Привет, ребята!\nСпасибо за ваши письма\nчитаем всем взводом", 'письмо'),
]


def GenreMessages(text):
    messages = [{'role': 'system', 'content': GENRE_PROMPT}]
    for example, answer in GENRE_EXAMPLES:
        messages += [{'role': 'user', 'content': example}, {'role': 'assistant', 'content': answer}]
    return messages + [{'role': 'user', 'content': text[:MAX_CHARS]}]


def ParseGenre(answer):
    word = answer.strip().lower()
    return next((g for g in GENRES if word.startswith(g[:4])), 'другое')


def Messages(text):
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT}]
    for example, answer in EXAMPLES:
        messages += [{'role': 'user', 'content': example}, {'role': 'assistant', 'content': answer}]
    return messages + [{'role': 'user', 'content': text[:MAX_CHARS]}]


def Load(name, bits):
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {'dtype': torch.bfloat16, 'device_map': 'auto'}
    if bits == 4:   # как в emotions.ipynb
        kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                                            bnb_4bit_compute_dtype=torch.bfloat16,
                                                            bnb_4bit_use_double_quant=True)
    # VL-модель (например, Qwen3-VL-8B, которая уже есть для расшифровки) тоже работает как текстовая
    auto = AutoModelForImageTextToText if '-VL-' in name else AutoModelForCausalLM
    return auto.from_pretrained(name, **kwargs).eval(), tokenizer


def Generate(model, tokenizer, texts, messages=Messages, max_new_tokens=MAX_NEW_TOKENS):
    """-> [(ответ, обрезан ли)]"""
    import torch
    prompts = [tokenizer.apply_chat_template(messages(t), tokenize=False, add_generation_prompt=True) for t in texts]
    inputs = tokenizer(prompts, return_tensors='pt', padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
    new = out[:, inputs['input_ids'].shape[1]:]
    stop = model.generation_config.eos_token_id
    stop = set(stop if isinstance(stop, list) else [stop]) | {tokenizer.eos_token_id, tokenizer.pad_token_id}
    return [(tokenizer.decode(row, skip_special_tokens=True).strip(), not stop.intersection(row.tolist()))
            for row in new]


GENRE_COLUMNS = ['genre', 'llm_response_genre']
EMOTION_COLUMNS = ['emotions', 'emotions_unverified', 'emotions_stoplist', 'emotions_merged',
                   'llm_response_emotions', 'truncated']


def Row(text, answer, truncated):
    found, unverified, stopped = Parse(answer, text, truncated)
    return {'emotions': ', '.join(found), 'emotions_unverified': ', '.join(unverified),
            'emotions_stoplist': ', '.join(stopped),
            'emotions_merged': ', '.join(dict.fromkeys(MERGE.get(e, e) for e in found)),
            'llm_response_emotions': answer, 'truncated': truncated}


def Summary(df):
    filled = lambda c: (df[c].fillna('') != '').mean()
    print(f'писем: {len(df)}; с эмоциями {filled("emotions"):.1%}, есть непроверенные {filled("emotions_unverified"):.1%}, '
          f'есть стоп-лист {filled("emotions_stoplist"):.1%}, ответ обрезан {df.truncated.mean():.1%}')
    explode = lambda d, c: d[c].fillna('').str.split(', ').explode().loc[lambda s: s != ''].value_counts()
    for author, part in df.groupby('author'):
        top = explode(part, 'emotions_merged')
        print(f'\n{author} ({len(part)} писем, с эмоциями {(part.emotions.fillna("") != "").mean():.0%}):')
        print('  ' + ', '.join(f'{e} {n}' for e, n in top.head(20).items()))
    print('\nнет в тексте (модель додумала):', ', '.join(f'{e} {n}' for e, n in explode(df, 'emotions_unverified').head(15).items()))
    print('стоп-лист:', ', '.join(f'{e} {n}' for e, n in explode(df, 'emotions_stoplist').head(15).items()))


def Table(df, texts, n_examples=5, seed=0):
    """Сводка как data/events/emotions/emotions_summary.csv: эмоция, сколько писем и постов, варианты форм
    с числами, ссылки на фото n_examples случайных писем с этой эмоцией (из разных постов) и их расшифровки
    (texts: photo_id → очищенный текст)"""
    rows = []
    for photo, event, found in zip(df.photo_id, df.event_id, df.emotions.fillna('')):
        for e in dict.fromkeys(x for x in found.split(', ') if x):
            rows.append((MERGE.get(e, e), e, photo, event))
    long = pd.DataFrame(rows, columns=['emotion', 'form', 'photo_id', 'event_id'])
    out = []
    for emotion, part in long.groupby('emotion'):
        forms = part.drop_duplicates(['photo_id', 'form']).form.value_counts()
        n_posts = part.event_id.nunique()
        row = {'emotion': emotion, 'n_letters': part.photo_id.nunique(), 'n_posts': n_posts,
               'share_letters': round(part.photo_id.nunique() / len(df), 4),
               'variants': ', '.join(f'{f} {n}' for f, n in forms.items())}
        # ссылки на сами фото писем (в посте их бывает много): случайное фото из каждого поста, затем случайные посты
        photos = part.drop_duplicates('photo_id').sample(frac=1, random_state=seed).drop_duplicates('event_id')
        sample = photos.photo_id.head(n_examples).tolist()
        for i in range(n_examples):
            row[f'example_{i + 1}_url'] = f'https://vk.com/photo{sample[i]}' if i < len(sample) else ''
        for i in range(n_examples):
            row[f'example_{i + 1}_text'] = texts.get(sample[i], '') if i < len(sample) else ''
        out.append(row)
    return pd.DataFrame(out).sort_values(['n_letters', 'emotion'], ascending=[False, True])


def Classify(model, tokenizer, letters, batch):
    """Жанр каждого непустого текста -> DataFrame photo_id, genre, llm_response_genre"""
    pool = letters[letters.text.str.strip() != '']
    pool = pool.assign(_len=pool.text.str.len()).sort_values('_len')
    texts, answers, start = pool.text.tolist(), [], time.time()
    for b in range(0, len(texts), batch):
        answers += [a for a, _ in Generate(model, tokenizer, texts[b:b + batch], GenreMessages, 5)]
        if b // batch % 20 == 0:
            print(f'жанр: {len(answers)}/{len(texts)}, {(time.time() - start) / len(answers):.2f} с на текст', flush=True)
    return pd.DataFrame({'photo_id': pool.photo_id.values, 'genre': [ParseGenre(a) for a in answers],
                         'llm_response_genre': answers})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dir', required=True, help='папка с letters_TAG.csv (clean.py) или verified_TAG.csv (verify.py)')
    parser.add_argument('--tag', required=True)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--bits', type=int, choices=[4, 16], default=4)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--min-words', type=int, default=5, help='короче — не письмо, а подпись или адрес')
    parser.add_argument('--reparse', action='store_true', help='заново разобрать сохранённые ответы, без LLM')
    parser.add_argument('--answers', help='с --reparse: CSV photo_id, llm_response_emotions, truncated '
                        '(ответы из colab/emotions.ipynb) вместо сохранённых ответов')
    parser.add_argument('--no-genre', action='store_true',
                        help='не определять жанр: эмоции для всех текстов, включая сочинения и изложения')
    parser.add_argument('--source', choices=['letters', 'verified'], default='letters',
                        help='letters: очищенные расшифровки letters_TAG.csv (clean.py); verified: проверенные '
                             'фрагменты verified_TAG.csv (verify.py), колонки жанра и эмоций дописываются в него же')
    args = parser.parse_args()
    if args.answers and not args.reparse:
        parser.error('--answers только вместе с --reparse')

    if args.source == 'verified':
        # текст письма — проверенные фрагменты (по одному в строке); результат — колонки в самом verified_TAG.csv
        out = os.path.join(args.dir, f'verified_{args.tag}.csv')
        saved = pd.read_csv(out, keep_default_na=False)
        base = saved.drop(columns=GENRE_COLUMNS + EMOTION_COLUMNS, errors='ignore')
        letters = base.rename(columns={'fragments': 'text'})
    else:
        out = os.path.join(args.dir, f'emotions_{args.tag}.csv')
        letters = pd.read_csv(os.path.join(args.dir, f'letters_{args.tag}.csv'), keep_default_na=False)
        saved = pd.read_csv(out, keep_default_na=False) if args.reparse else None
    if args.answers:
        answers = pd.read_csv(args.answers, keep_default_na=False, dtype={'photo_id': str})
        saved = saved.drop(columns=['llm_response_emotions', 'truncated'], errors='ignore')
        saved = saved.merge(answers[['photo_id', 'llm_response_emotions', 'truncated']], on='photo_id', how='left')
        saved[['llm_response_emotions', 'truncated']] = saved[['llm_response_emotions', 'truncated']].fillna('')
        print(f'ответы из {args.answers}: {(saved.llm_response_emotions != "").sum()} текстов', flush=True)
    texts = dict(zip(letters.photo_id, letters.text))

    genre = None
    if args.reparse:
        if not args.no_genre and 'genre' in saved:
            genre = saved.loc[saved.genre != '', ['photo_id'] + GENRE_COLUMNS]
        df = saved[saved.llm_response_emotions != ''] if args.source == 'verified' else saved
        rows = [Row(texts.get(p, ''), a, t in (True, 'True'))
                for p, a, t in zip(df.photo_id, df.llm_response_emotions, df.truncated)]
        df = pd.concat([df[['photo_id', 'event_id', 'author', 'words']].reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    else:
        model, tokenizer = Load(args.model, args.bits)
        if not args.no_genre:
            genre = Classify(model, tokenizer, letters, args.batch)
            print('жанры:', genre.genre.value_counts().to_dict(), flush=True)
            letters = letters[letters.photo_id.isin(genre.photo_id[genre.genre == 'письмо'])]
        letters = letters[letters.words.astype(int) >= args.min_words]
        letters = letters.assign(_len=letters.text.str.len()).sort_values('_len')   # меньше паддинга в пачке
        print(f'писем с текстом >= {args.min_words} слов: {len(letters)}', flush=True)
        start, answers = time.time(), []
        batch_texts = letters.text.tolist()
        for b in range(0, len(batch_texts), args.batch):
            answers += Generate(model, tokenizer, batch_texts[b:b + args.batch])
            if b // args.batch % 10 == 0:
                print(f'{len(answers)}/{len(batch_texts)}, {(time.time() - start) / len(answers):.2f} с на письмо', flush=True)
        rows = [Row(t, a, tr) for t, (a, tr) in zip(batch_texts, answers)]
        df = pd.concat([letters[['photo_id', 'event_id', 'author', 'words']].reset_index(drop=True),
                        pd.DataFrame(rows)], axis=1)

    # только письма: сочинения, изложения и прочее не входят ни в сводку, ни в списки
    everything = letters if genre is None else letters[letters.photo_id.isin(genre.photo_id[genre.genre == 'письмо'])]
    if genre is not None:
        df = df[df.photo_id.isin(everything.photo_id)]
    if args.source == 'verified':
        # короткие, пустые (кучи писем) и не письма остаются с пустыми колонками эмоций
        merged = base
        if genre is not None:
            merged = merged.merge(genre, on='photo_id', how='left')
        merged = merged.merge(df[['photo_id'] + EMOTION_COLUMNS], on='photo_id', how='left')
        columns = [c for c in GENRE_COLUMNS + EMOTION_COLUMNS if c in merged]
        merged[columns] = merged[columns].fillna('')
        merged.to_csv(out, index=False)
        prefix = 'verified_'
    else:
        if genre is not None:
            df = df.merge(genre, on='photo_id', how='left')
        df.to_csv(out, index=False)
        prefix = ''
    if genre is not None:
        print('жанры:', genre.genre.value_counts().to_dict())
    Summary(df)
    print(out)
    # сводка — только письма детей, для сравнения с постами; взрослые и неизвестные авторы не входят
    children = df[df.author == 'child']
    summary = os.path.join(args.dir, f'emotions_summary_{prefix}{args.tag}.csv')
    Table(children, texts).to_csv(summary, index=False)
    print(summary, f'(письма детей: {len(children)})')
    # ответы солдат — просто списком: их мало, читать целиком
    soldiers = everything[everything.author == 'soldier'].merge(df[['photo_id', 'emotions_merged']], on='photo_id', how='left')
    soldiers = pd.DataFrame({'post_url': 'https://vk.com/wall' + soldiers.event_id,
                             'photo_url': 'https://vk.com/photo' + soldiers.photo_id,
                             'emotions': soldiers.emotions_merged.fillna(''), 'text': soldiers.text})
    path = os.path.join(args.dir, f'soldier_letters_{prefix}{args.tag}.csv')
    soldiers.to_csv(path, index=False)
    print(path, f'(ответы солдат: {len(soldiers)})')
    # все письма с текстом (тип по VLM — письмо или открытка) — просто тексты со ссылками на фото
    plain = everything[(everything.text.str.strip() != '') & everything.type.isin(['letter', 'postcard'])]
    path = os.path.join(args.dir, f'letters_texts_{prefix}{args.tag}.csv')
    pd.DataFrame({'text': plain.text, 'photo_url': 'https://vk.com/photo' + plain.photo_id}).to_csv(path, index=False)
    print(path, f'(письма с текстом: {len(plain)})')


if __name__ == '__main__':
    main()

"""Повторный разбор ответов модели об эмоциях детей (letters/posts_emotions/emotions.ipynb), без повторного запуска LLM.

Вход:  data/events/emotions/parts/part_*.csv (сырые ответы модели, колонка llm_response_emotions)
       data/events/topics/llm_topics_*.csv (тексты постов для проверки)
Выход: data/events/emotions/emotions_categories_1_2.csv

Что исправлено по сравнению с разбором в ноутбуке:
  - эмоции приводятся к словарной форме (гордимся -> гордиться, рады -> рад);
  - сбой модели «pleasantно» -> «приятно», прочая латиница отбрасывается (раньше от слова оставалось «но»);
  - если модель сама себя исправила («Корректировка: …», «Итог: …»), берётся последний ответ, а не первая строка;
  - проверка «эмоция есть в тексте» — по началу слова, а не по точной лемме (гордость ~ гордимся, опечатки в окончаниях);
  - расширен стоп-лист (старание, ответственность, желание, душа…), служебные слова отбрасываются;
  - колонка emotions_merged: однокоренные формы сведены к одной эмоции (гордиться, гордый -> гордость);
  - (после писем солдатам, letters/emotions.py) стоп-лист: знать, думать, помнить…; любим -> любовь,
    бояться -> страх, жаль -> сожаление; ответ длиннее двух слов («вернуться живыми домой») — не эмоция.
Запуск: python3.11 letters/posts_emotions/parse_emotions.py
"""
import os
import re
import glob
from functools import lru_cache
import pandas as pd
import pymorphy3

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
PARTS_GLOB = os.path.join(ROOT, 'data', 'events', 'emotions', 'parts', 'part_*.csv')
TOPICS_GLOB = os.path.join(ROOT, 'data', 'events', 'topics', 'llm_topics_*.csv')
OUTPUT_FILE = os.path.join(ROOT, 'data', 'events', 'emotions', 'emotions_categories_1_2.csv')

# не эмоции — по словарной форме (ё -> е)
STOPLIST = {
    # как в ноутбуке
    'спасибо', 'пожелание', 'пожелать', 'слово', 'поддержка', 'поддерживать', 'забота', 'помощь', 'участие', 'внимание',
    'теплый', 'тепло', 'ободряющий', 'ободрять', 'искренний', 'искренне', 'добрый', 'душевный', 'трогательный',
    'сердечный', 'светлый', 'добро', 'патриотизм', 'патриотический', 'мужество', 'героизм', 'доброта', 'милосердие',
    'мир', 'удача', 'победа', 'возвращение', 'здоровье', 'нет',
    # добавлено: качества, действия и общие слова, а не эмоции
    'старание', 'стараться', 'усердие', 'ответственность', 'желание', 'хотеть', 'душа', 'понимание', 'эмоция',
    'положительный', 'внимательность', 'гражданство', 'гражданский', 'активность', 'сила', 'дух',
    # добавлено после писем солдатам: мысли, речь и действия, а не эмоции
    'знать', 'думать', 'понимать', 'помнить', 'считать', 'сказать', 'быть', 'хотеться', 'желать',
    'помочь', 'поддержать', 'вернуться', 'держаться', 'защищать', 'рисовать',
}
# однокоренные формы -> одна эмоция (для подсчётов, колонка emotions_merged)
GROUPS = {
    'гордость': ['гордиться', 'гордый'],
    'радость': ['рад', 'радостный', 'радостно', 'радоваться', 'обрадоваться', 'радовать', 'порадовать', 'обрадовать'],
    'надежда': ['надеяться', 'надеиться'],
    'счастье': ['счастливый', 'счастливо'],
    'удовольствие': ['довольный'],
    'приятно': ['приятный'],
    'вера': ['верить'],
    'волнение': ['волнительный', 'волнующий', 'волноваться', 'взволновать'],
    'нравиться': ['понравиться'],
    'веселье': ['весело', 'веселый', 'веселиться'],
    'ожидание': ['ждать', 'ожидать'],
    'переживание': ['переживать'],
    'благодарность': ['благодарный', 'благодарить', 'поблагодарить', 'глубокий благодарность'],
    'признательность': ['признательный'],
    'сожаление': ['жаль', 'жалко', 'жалеть'],
    'интерес': ['интересно', 'интересный', 'заинтересовать', 'заинтересоваться'],
    'уверенность': ['уверенный', 'уверить'],
    'сопереживание': ['сопереживать'],
    'любовь': ['любить', 'любимый'],
    'увлечение': ['увлекательно', 'увлекательный', 'увлечь', 'увлеченно'],
    'вдохновение': ['вдохновить', 'вдохновлять'],
    'впечатление': ['впечатлить'],
    'восхищение': ['восхищаться', 'восхитить'],
    'воодушевление': ['воодушевленно', 'воодушевить', 'воодушевленный'],
    'трепет': ['трепетно'],
    'удивление': ['удивить'],
    'восторг': ['восторженный'],
    'грусть': ['грустно', 'грустный'],
    'страх': ['страшно', 'страшный', 'бояться'],
    'уважение': ['уважать', 'уважительный отношение'],
    'мечта': ['мечтать'],
    'смех': ['смеяться'],
}
MERGE = {form: main for main, forms in GROUPS.items() for form in forms}
# служебные слова в ответе («радость от …») — не эмоции
FUNCTION_POS = {'PREP', 'CONJ', 'PRCL', 'NPRO'}
NO_ANSWER = re.compile(r'^\s*(?:нет|не\s+указан\w*|отсутству\w*|-+|—)\s*\.?\s*$', re.I)
# модель сама себя поправила — тогда верный ответ в конце
CORRECTION = re.compile(r'корректир|итог|правильн\w* ответ|исправл|перепровер|повторн\w* проверк|ответ будет', re.I)
LATIN_PLEASANT = re.compile(r'pleasant\w*', re.I)
MAX_ITEM_LEN = 40
MAX_ITEM_WORDS = 2   # «глубокая благодарность» — да, «вернуться живыми домой» — уже не эмоция

morph = pymorphy3.MorphAnalyzer()


# pymorphy иногда выбирает не тот разбор: «рады» -> «рада» (сущ.)
# «вы любимы» -> «любим» (сущ.), а не «любимый»
LEMMA_FIX = {'рада': 'рад', 'счастие': 'счастье', 'любим': 'любимый'}


@lru_cache(maxsize=300_000)
def Lemma(word):
    lemma = morph.parse(word)[0].normal_form.replace('ё', 'е')
    return LEMMA_FIX.get(lemma, lemma)


def Prefix(lemma):
    """Начало слова для поиска в тексте: гордость ~ гордимся, воодушевление ~ воодушивлением"""
    if len(lemma) <= 4:
        return lemma[:3]
    return lemma[:5] if len(lemma) >= 10 else lemma[:4]


# слова с тем же началом, но не эмоции: «ради» ~ рад, «благодаря вам» ~ благодарность, «страна» ~ страх
FALSE_FRIENDS = {'ради', 'радист', 'радио', 'радиус', 'благодаря', 'благо', 'надя', 'труд', 'страна', 'странный',
                 'страница', 'вернуть', 'вернуться', 'верно', 'верх', 'верхний', 'вертолет'}


def InText(lemma, text_low):
    """Эмоция есть в тексте: по началу слова, а если не совпало — по словарной форме (любовь ~ любви)"""
    for word in re.findall(r'(?<![а-я])' + re.escape(Prefix(lemma)) + r'[а-я]*', text_low):
        if Lemma(word) not in FALSE_FRIENDS or Lemma(word) == lemma:
            return True
    return lemma in {Lemma(w) for w in re.findall(r'[а-я]+', text_low)}


def AnswerLine(response):
    """Строка с ответом: первая, а если модель себя исправляла — последняя похожая на ответ"""
    lines = [l.strip(' *#/-`') for l in str(response).strip().split('\n')]
    lines = [l for l in lines if l]
    if not lines:
        return ''
    line = lines[0]
    if len(lines) > 1 and CORRECTION.search(response):
        answers = [l for l in lines[1:] if not l.endswith(':') and len(l) <= 120 and not CORRECTION.search(l)]
        if answers:
            line = answers[-1]
    if '->' in line:  # «хотим передать… -> нет»
        line = line.rsplit('->', 1)[1]
    return line


def Parse(response, text, truncated=False):
    """-> (эмоции, нет в тексте, стоп-лист)"""
    line = LATIN_PLEASANT.sub('приятно', AnswerLine(response))
    if NO_ANSWER.match(line):
        return [], [], []
    items = re.split(r'[,;]', line)
    if truncated and len(items) > 1:
        items = items[:-1]  # последний элемент оборван
    text_low = str(text).lower().replace('ё', 'е')
    found, unverified, stopped = [], [], []
    for item in items:
        if len(item.strip()) > MAX_ITEM_LEN:
            continue
        # только целиком кириллические слова: обрывки вроде «suçастие» отбрасываем
        tokens = (t.strip('.!?:«»"()[]*') for t in item.lower().split())
        words = [t for t in tokens if re.fullmatch(r'[а-яё]+(?:-[а-яё]+)?', t)]
        words = [w for w in words if morph.parse(w)[0].tag.POS not in FUNCTION_POS]
        lemmas = [Lemma(w) for w in words]
        for l in lemmas:
            if l in STOPLIST and l != 'нет' and l not in stopped:
                stopped.append(l)
        kept = [l for l in lemmas if l not in STOPLIST]
        # фраза с глаголом из стоп-листа — действие или пожелание целиком («вернуться живыми домой», «хотелось бы увидеть»)
        phrase_verb = len(lemmas) > 1 and any(l in STOPLIST and morph.parse(w)[0].tag.POS in {'INFN', 'VERB'}
                                              for w, l in zip(words, lemmas))
        if not kept or len(kept) > MAX_ITEM_WORDS or phrase_verb:
            continue
        emotion = ' '.join(kept)
        in_text = all(InText(l, text_low) for l in kept)
        target = found if in_text else unverified
        if emotion not in target:
            target.append(emotion)
    return found, unverified, stopped


def Main():
    em = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in sorted(glob.glob(PARTS_GLOB))])
    print(f'Ответов: {len(em)}, уникальных постов: {em["id"].nunique()}')
    ids = set(em['id'])
    texts = {}
    for f in glob.glob(TOPICS_GLOB):
        for chunk in pd.read_csv(f, usecols=['id', 'post_text'], dtype=str, chunksize=200_000):
            chunk = chunk[chunk['id'].isin(ids)]
            texts.update(zip(chunk['id'], chunk['post_text'].fillna('')))
    print(f'Текстов найдено: {len(texts)}')
    parsed = [Parse(r, texts.get(i, ''), t == 'True')
              for i, r, t in zip(em['id'], em['llm_response_emotions'], em['truncated'])]
    em['emotions'] = [', '.join(p[0]) for p in parsed]
    em['emotions_unverified'] = [', '.join(p[1]) for p in parsed]
    em['emotions_stoplist'] = [', '.join(p[2]) for p in parsed]
    em['emotions_merged'] = [', '.join(dict.fromkeys(MERGE.get(e, e) for e in p[0])) for p in parsed]
    em.to_csv(OUTPUT_FILE, index=False)
    print(f'{OUTPUT_FILE}: {len(em)} постов, с эмоциями {(em["emotions"] != "").sum()}, '
          f'только непроверенные {((em["emotions"] == "") & (em["emotions_unverified"] != "")).sum()}')


if __name__ == '__main__':
    for answer, text in [
        ('гордимся, рады', 'Ребята сказали: мы гордимся вами! Дети были рады'),
        ('pleasantно, радость', 'Детям было приятно, радость переполняла'),
        ('поддержка\n\n// Корректировка:\nнет', 'Ребята сплели сеть'),
        ('гордость, воодушевление', 'С трепетом и воодушивлением писали: мы гордимся вами'),
        ('старание, искренняя благодарность', 'с большим старанием, выразили благодарность'),
    ]:
        print(repr(answer), '->', Parse(answer, text))
    Main()

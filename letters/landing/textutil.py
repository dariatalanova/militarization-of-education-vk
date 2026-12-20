"""Тексты писем для лендинга: маскировка имён, леммы для облака слов, строки-примеры эмоций."""
import re
from functools import lru_cache

import pymorphy3

MORPH = pymorphy3.MorphAnalyzer()
NAME = '[имя]'
WORD = re.compile(r'[А-ЯЁа-яё]+(?:-[А-ЯЁа-яё]+)*')

# слова, которые pymorphy3 считает именами, но в письмах это обычно не имена людей (или публичные фигуры)
NOT_NAMES = {'вера', 'надежда', 'любовь', 'слава', 'мир', 'победа', 'россия', 'родина', 'отечество', 'бог',
             'господь', 'путин', 'суворов', 'кутузов', 'жуков', 'невский', 'донбасс', 'роса', 'звезда', 'дорогой',
             'солдат', 'боец', 'герой', 'защитник', 'спасибо', 'привет', 'здравствуй', 'здравствуйте', 'мама',
             'папа', 'брат', 'дед', 'победы', 'победу', 'зов', 'буду', 'жду', 'лиса'}

# части речи для облака слов: существительные, прилагательные, глаголы, наречия
KEEP_POS = {'NOUN', 'ADJF', 'ADJS', 'VERB', 'INFN', 'ADVB', 'PRTF', 'PRTS', 'GRND', 'COMP', 'PRED'}
# служебные и пустые по смыслу слова, которые проходят фильтр частей речи
STOP = {
    'быть', 'мочь', 'весь', 'свой', 'это', 'который', 'такой', 'так', 'ещё', 'еще', 'тоже', 'также', 'вот', 'там',
    'тут', 'здесь', 'очень', 'самый', 'сам', 'каждый', 'другой', 'какой', 'всегда', 'когда', 'тогда', 'потом',
    'сейчас', 'теперь', 'уже', 'просто', 'именно', 'всё', 'все', 'стать', 'делать', 'сделать', 'хотеть',
    'один', 'наш', 'ваш', 'твой', 'мой', 'год', 'время', 'раз', 'хотеться', 'знать', 'сказать', 'говорить',
    'класс', 'ученик', 'ученица', 'школа', 'письмо', 'писать', 'написать', 'зовут', 'звать', 'лет', 'город',
    'область', 'край', 'район', 'село', 'посёлок', 'поселок', 'много', 'немного', 'большой', 'должный', 'нужно',
    'можно', 'надо', 'имя', 'свидание', 'голова', 'привет', 'потому', 'только', 'где', 'находиться', 'дело', 'слово', 'январь', 'февраль', 'март', 'апрель', 'май', 'июнь', 'июль', 'август', 'сентябрь', 'октябрь', 'ноябрь', 'декабрь', 'целый', 'главное', 'видеть', 'идти', 'ходить', 'этот', 'тот', 'есть', 'дорогой', 'день', 'человек', 'хороший', 'новый', 'хорошо', 'ты', 'вы', 'я', 'мы', 'он', 'она', 'они', 'оно', 'нибудь', 'что', 'чтобы',
}


@lru_cache(maxsize=200_000)
def Parse(word):
    return MORPH.parse(word)[0]


def IsName(word, first=False):
    """Слово с большой буквы — имя, фамилия или отчество: pymorphy3 считает его именем или отчеством с суммарной вероятностью > 0.5,
    или среди разборов есть фамилия, или (не в начале предложения) слова нет в словаре — так ловятся редкие
    фамилии («Вайднерова»). Лишняя маска лучше пропущенного имени ребёнка."""
    if not word[:1].isupper() or word.lower() in NOT_NAMES or len(word) < 3:
        return False
    parses = MORPH.parse(word)
    if sum(p.score for p in parses if {'Name', 'Patr'} & set(p.tag.grammemes)) > 0.5:
        return True
    if any('Surn' in p.tag.grammemes for p in parses):
        return True
    return not first and not parses[0].is_known


def Mask(text):
    """Имена, фамилии и отчества -> [имя]. Слово с большой буквы рядом с маской («[имя] Серых») — тоже маска;
    подряд идущие маски сливаются в одну."""
    if not isinstance(text, str):
        return ''
    tokens = re.split(r'(\s+)', text)
    words = [i for i, t in enumerate(tokens) if WORD.fullmatch(t.strip('.,!?:;«»"()—-'))]
    masked = set()
    for k, i in enumerate(words):
        prev = tokens[words[k - 1]] if k else ''
        first = k == 0 or prev.rstrip()[-1:] in '.!?' or '\n' in ''.join(tokens[words[k - 1] + 1:i])
        if IsName(tokens[i].strip('.,!?:;«»"()—-'), first):
            masked.add(k)
    for k in sorted(masked):   # соседи маски с большой буквы
        for j in (k - 1, k + 1):
            if 0 <= j < len(words) and j not in masked:
                w = tokens[words[j]].strip('.,!?:;«»"()—-')
                if w[:1].isupper() and w.lower() not in NOT_NAMES and len(w) >= 3 and not Parse(w.lower()).tag.POS in {'VERB', 'ADVB', 'PREP', 'CONJ', 'NPRO'} and 'Geox' not in Parse(w).tag.grammemes and Parse(w.lower()).normal_form not in STOP:
                    masked.add(j)
    for k in masked:
        i = words[k]
        core = tokens[i].strip('.,!?:;«»"()—-')
        tokens[i] = tokens[i].replace(core, NAME, 1)
    out = ''.join(tokens)
    return re.sub(rf'{re.escape(NAME)}(?:\s+{re.escape(NAME)})+', NAME, out)


FIX = {'дорога': None, 'родный': 'родной'}   # «Дорогой солдат» pymorphy3 разбирает как «дорога»


def Lemma(word):
    w = word.lower()
    if w.startswith('дорог') and w not in {'дорога', 'дороги', 'дорогу', 'дороге', 'дорог', 'дорогам', 'дорогами'}:
        return 'дорогой'
    lemma = Parse(w).normal_form.replace('ё', 'е')
    return FIX.get(lemma) or lemma


def Lemmas(text):
    # содержательные леммы текста (без имён, служебных слов и слов короче 3 букв)
    out = []
    for m in WORD.finditer(text or ''):
        word = m.group()
        if IsName(word):
            continue
        p = Parse(word.lower())
        lemma = Lemma(word)
        if p.tag.POS in KEEP_POS and len(lemma) >= 3 and lemma not in STOP:
            out.append(lemma)
    return out


SENTENCE = re.compile(r'(?<=[.!?])\s+|\n+')
FIRST_PERSON = re.compile(r'\b(?:я|мы|мне|нам|меня|нас)\b', re.I)


def Examples(text, lemmas, max_words=30):
    """Предложения письма с одной из лемм эмоции -> [(оценка, пример)]. Найденное слово в **…**, имена
    замаскированы. Оценка выше у предложений от первого лица (эмоция автора, а не приписанная солдату),
    цельных (с большой буквы и с точкой в конце), без пропусков и средней длины."""
    flat = re.sub(r'(\w)-\n(\w)', r'\1\2', text or '')
    out = []
    for sentence in (x.strip() for x in SENTENCE.split(flat)):
        words = sentence.split()
        if not words or not any(Lemma(w) in lemmas for w in WORD.findall(sentence)):
            continue
        if len(words) > max_words:
            continue
        score = (2 * bool(FIRST_PERSON.search(sentence)) + sentence[:1].isupper() + (sentence[-1:] in '.!?')
                 + (5 <= len(words) <= 22) - 2 * ('[...]' in sentence))
        snippet = WORD.sub(lambda m: f'**{m.group()}**' if Lemma(m.group()) in lemmas else m.group(), Mask(sentence))
        # «тебе страшно», «вы, наверно, боитесь» — чувство, приписанное солдату, а не автору письма
        if re.search(r'\b(?:тебе|вам|ты|вы|тебя|вас)\b(?:\s+\S+){0,3}\s+\*\*', snippet, re.I):
            score -= 3
        out.append((score, snippet))
    return out

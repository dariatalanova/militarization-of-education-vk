"""Лендинг «Письма солдатам»: статическая страница с итогами расшифровки писем (дополнительная работа к проекту
по машинному обучению). Собирается из результатов в data/letters/all/ в папку data/letters/landing/:
index.html, style.css, wordcloud.png и img/ (фото галереи с размытыми лицами). Папку можно открыть локально или
выложить на любой статический сервер как есть.

Что на странице:
- путь данных: от фото постов про письма до проверенных фрагментов (числа из README и результатов);
- галерея: случайные читаемые письма детей (по одному на пост) и ответы солдат — фото с размытыми лицами
  (rag_tool/app/faces.py) и проверенный текст; ссылок на исходные фото VK на странице нет;
- облако слов на английском: леммы детских писем без служебных слов и имён, переведённые по words_en.py;
  вес — число писем со словом;
- эмоции: доля детских писем с эмоцией против доли постов школ (форматы 1–2), где эта эмоция приписана детям,
  и примеры из писем.
- галерея: по 50 случайных писем детей и ответов солдат в горизонтальных лентах.
Имена, фамилии и отчества в текстах заменены на [имя] (textutil.Mask). Переводы примеров на английский —
необязательный файл data/letters/all/translations_en.json ({текст примера: перевод}).

    .venv/bin/python letters/landing/build.py            # фото галереи скачиваются один раз
    open data/letters/landing/index.html
"""
import argparse
import html
import json
import re
import shutil
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'rag_tool' / 'app'))
sys.path.insert(0, str(HERE.parent))
from textutil import MORPH, Examples, Lemmas, Mask  # noqa: E402
from words_en import WORDS_EN  # noqa: E402
from photos import Fetch  # noqa: E402

RESULTS = ROOT / 'data' / 'letters' / 'all'
OUT = ROOT / 'data' / 'letters' / 'landing'
TAG = 'qwen3vl32b_frag'
FONT = '/System/Library/Fonts/Supplemental/Georgia.ttf'
SEED = 7
N_CHILD = 50          # писем детей в галерее
N_SOLDIER = 50        # ответов солдат в галерее
N_EMOTIONS = 11       # эмоций на графике
NOT_EMOTIONS = {'молиться'}   # не эмоция: на странице не показывается
N_EXAMPLES = 3        # примеров на эмоцию и на слово
N_WORDS = 24          # частых слов с примерами под облаком
# цвет слова в облаке = часть речи английского слова (по первой русской лемме, с поправками ниже)
POS_COLORS = {'noun': '#2b4a7a', 'verb': '#a3402a', 'adj': '#2f6b4f', 'adv': '#9a7a3c'}
POS_RU = {'NOUN': 'noun', 'INFN': 'verb', 'VERB': 'verb', 'ADJF': 'adj', 'ADJS': 'adj', 'PRTF': 'adj', 'PRTS': 'adj'}
POS_FIX = {'proud': 'adj', 'sure': 'adj', 'afraid': 'adj', 'glad': 'adj', 'hard': 'adj', 'calm': 'adj',
           'scary': 'adj', 'home': 'noun', 'dear ones': 'noun', 'loved ones': 'noun', 'stranger': 'noun',
           'soon': 'adv'}
# многозначные леммы: пример к слову берём, только если в нём нужное значение
WORD_SENSE = {
    'peace': r'(?:за|к)\s+\*\*мир|\*\*мир[ауе]?\*\*\s+(?:на|во|над)\b|\*\*мира\*\*\s+(?:и|всем)\b',   # не «мир» = свет
    'dear ones': r'\*\*родн(?:ые|ых|ым|ыми)\*\*(?!\s+(?:кра|мест|стран|земл|город|сел|дом|школ|улиц))',  # родные = семья
}
POSTS_WITH_EMOTIONS = 'data/events/emotions/emotions_categories_1_2.csv'

# числа пути данных (letters/README.md, проверено 2026-12-16)
FUNNEL = {'posts': 201_161, 'photos': 945_385, 'clip': 9_553, 'clip_posts': 7_747, 'piles': 5_251}

EMOTIONS_EN = {
    'гордость': 'pride', 'вера': 'faith, belief', 'надежда': 'hope', 'ожидание': 'waiting',
    'любовь': 'love', 'восхищение': 'admiration', 'радость': 'joy', 'благодарность': 'gratitude',
    'переживание': 'worry', 'страх': 'fear', 'уверенность': 'confidence', 'молиться': 'praying',
    'уважение': 'respect', 'спокойно': 'feeling safe', 'скучать': 'missing someone', 'волнение': 'anxiety',
    'мечта': 'dreaming', 'тревога': 'alarm', 'сожаление': 'regret', 'грусть': 'sadness', 'интерес': 'interest',
    'удовольствие': 'pleasure', 'признательность': 'appreciation', 'энтузиазм': 'enthusiasm', 'трепет': 'awe',
    'теплота': 'warmth',
}



def Esc(text):
    return html.escape(str(text), quote=True)


def Rich(text):
    # **слово** -> <mark>, остальное экранируется
    return re.sub(r'\*\*(.+?)\*\*', r'<mark>\1</mark>', Esc(text))


# ---------- данные ----------

def Letters():
    v = pd.read_csv(RESULTS / f'verified_{TAG}.csv')
    letters = v[v.genre.eq('письмо') & v.fragments.notna()].copy()
    return v, letters


def ImageUrls(photo_ids):
    # ссылки на фото из data/photos/photos.csv (2,7 GB, кусками)
    ids = set(photo_ids)
    parts = [c[c.photo_id.isin(ids)] for c in pd.read_csv(ROOT / 'data' / 'photos' / 'photos.csv',
                                                          usecols=['photo_id', 'url', 'url_604'],
                                                          chunksize=1_000_000)]
    return pd.concat(parts).drop_duplicates('photo_id').set_index('photo_id')


def SaveBlurred(urls, path, side=1100):
    # фото -> лица размыты (детектор интерфейса) -> JPEG; без проверки лиц фото не сохраняется
    from faces import Blur, Detect
    image, error = Fetch(urls)
    if image is None:
        return error
    image.thumbnail((side, side))
    bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    ok, data = cv2.imencode('.jpg', Blur(bgr, Detect(bgr)), [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return 'не удалось сохранить'
    path.write_bytes(data.tobytes())
    return None


def Gallery(letters, refresh):
    child = letters[letters.author.eq('child') & letters.readable.eq('full') & ~letters.pile.astype(bool)
                    & letters.type.isin(['letter', 'postcard']) & letters.words.between(40, 110)]
    child = (child.sample(frac=1, random_state=SEED).drop_duplicates('event_id').head(N_CHILD)
             .assign(group='child'))
    soldier = letters[letters.author.eq('soldier') & letters.words.ge(12)].drop_duplicates('event_id')
    soldier = soldier.sample(frac=1, random_state=SEED).head(N_SOLDIER).assign(group='soldier')
    items = pd.concat([child, soldier], ignore_index=True)

    img = OUT / 'img'
    img.mkdir(parents=True, exist_ok=True)
    cache = OUT / 'gallery.json'   # photo_id -> имя файла: фото не скачиваются заново
    done = {} if refresh or not cache.exists() else json.loads(cache.read_text())
    todo = items[~items.photo_id.isin(done)]
    if len(todo):
        urls = ImageUrls(todo.photo_id)
        names = {pid: f'{len(done) + k:03d}.jpg' for k, pid in enumerate(todo.photo_id)}
        def Job(pid):
            if pid not in urls.index:
                return pid, 'нет ссылки'
            return pid, SaveBlurred([urls.at[pid, 'url'], urls.at[pid, 'url_604']], img / names[pid])
        with ThreadPoolExecutor(8) as pool:
            for pid, error in pool.map(Job, todo.photo_id):
                if error is None:
                    done[pid] = names[pid]
                else:
                    print('фото не сохранено:', pid, error)
        cache.write_text(json.dumps(done, indent=1))
    items = items[items.photo_id.isin(done)].copy()
    items['file'] = items.photo_id.map(done)
    for f in img.glob('*.jpg'):   # фото, которых больше нет в галерее, удаляются
        if f.name not in set(items.file):
            f.unlink()
            done = {k: v for k, v in done.items() if v != f.name}
    cache.write_text(json.dumps(done, indent=1))
    items['shown'] = items.fragments.map(Mask)
    return items


def Pos(word, sources):
    if word in POS_FIX:
        return POS_FIX[word]
    return POS_RU.get(MORPH.parse(sources[word][0])[0].tag.POS, 'adv')


def WordCloudImage(letters):
    """Облако слов на английском: леммы детских писем -> английские значения (words_en.py); вес слова — число
    писем, где есть хотя бы одна из его лемм. Фон прозрачный: под облаком — фон страницы (лист в клетку)."""
    from wordcloud import WordCloud
    child = letters[letters.author.eq('child')]
    df, sources = Counter(), {}
    for text in child.fragments:
        lemmas = set(Lemmas(text))
        df.update({WORDS_EN[l] for l in lemmas if l in WORDS_EN})
    for lemma, word in WORDS_EN.items():
        sources.setdefault(word, []).append(lemma)
    cloud = WordCloud(width=1600, height=900, mode='RGBA', background_color=None, font_path=FONT, max_words=150,
                      prefer_horizontal=0.95, relative_scaling=0.45, random_state=SEED,
                      color_func=lambda word, **k: POS_COLORS[Pos(word, sources)])
    cloud.generate_from_frequencies(dict(df.most_common(150))).to_file(str(OUT / 'wordcloud.png'))
    return df, sources, len(child)


def EmotionTable(letters):
    summary = pd.read_csv(RESULTS / f'emotions_summary_verified_{TAG}.csv')
    posts = pd.read_csv(ROOT / 'data' / 'events' / 'emotions' / 'emotions_summary.csv', usecols=['emotion', 'n_posts'])
    n_posts = sum(len(c) for c in pd.read_csv(ROOT / POSTS_WITH_EMOTIONS, usecols=['id'], chunksize=200_000))
    summary = summary[~summary.emotion.isin(NOT_EMOTIONS)]
    top = summary.head(N_EMOTIONS).merge(posts.rename(columns={'n_posts': 'posts_with'}), on='emotion', how='left')
    top['share_posts'] = top.posts_with.fillna(0) / n_posts
    child = letters[letters.author.eq('child')].sample(frac=1, random_state=SEED)
    merged = child.emotions_merged.fillna('').str.split(', ')
    used = set()   # одно предложение — пример только одной эмоции
    rows = []
    for r in top.itertuples():
        lemmas = {v.rsplit(' ', 1)[0] for v in str(r.variants).split(', ')}
        # примеры: лучшие предложения из детских писем с этой эмоцией, из разных постов
        found = []
        for (_, letter), emotions in zip(child.iterrows(), merged):
            if r.emotion in emotions:
                best = max(Examples(letter.fragments, lemmas), default=None)
                if best:
                    found.append((best[0], letter.event_id, best[1]))
        found.sort(key=lambda x: -x[0])
        examples, posts_seen = [], set()
        for _, post, text in found:
            plain = text.replace('**', '')
            if post not in posts_seen and plain not in used:
                examples.append(text)
                posts_seen.add(post)
                used.add(plain)
            if len(examples) == N_EXAMPLES:
                break
        rows.append({'emotion': r.emotion, 'en': EMOTIONS_EN.get(r.emotion, ''), 'n_letters': int(r.n_letters),
                     'share_letters': float(r.share_letters), 'share_posts': float(r.share_posts),
                     'examples': examples})
    return rows, used


def WordExamples(letters, df, sources, used):
    """Примеры к N_WORDS частым словам облака: лучшие предложения детских писем с одной из лемм слова,
    из разных постов; предложения, уже показанные у эмоций или у другого слова, не повторяются."""
    child = letters[letters.author.eq('child')].sample(frac=1, random_state=SEED)
    rows = []
    for word, n in df.most_common(N_WORDS):
        lemmas = set(sources.get(word, []))
        found = []
        for letter in child.itertuples():
            sense = WORD_SENSE.get(word)
            best = max((x for x in Examples(letter.fragments, lemmas) if not sense or re.search(sense, x[1], re.I)),
                       default=None)
            if best:
                found.append((best[0], letter.event_id, best[1]))
        found.sort(key=lambda x: -x[0])
        examples, posts_seen = [], set()
        for _, post, text in found:
            plain = text.replace('**', '')
            if post not in posts_seen and plain not in used:
                examples.append(text)
                posts_seen.add(post)
                used.add(plain)
            if len(examples) == N_EXAMPLES:
                break
        rows.append({'en': word, 'ru': ', '.join(sources.get(word, [])[:2]), 'n': n, 'examples': examples})
    return rows


# ---------- страница ----------

def Bar(value, scale, cls):
    return f'<span class="bar {cls}" style="width:{100 * value / scale:.1f}%"></span>'


def Page(stats, items, words, n_child, emotions, translations, gallery_en):
    def Pct(x):
        return f'{100 * x:.1f}%' if x < 0.1 else f'{100 * x:.0f}%'

    def Card(r):
        english = gallery_en.get(r.photo_id, '')
        text = Esc(english or r.shown).replace('\n', '<br>')
        label = 'Soldier’s reply' if r.group == 'soldier' else 'Child’s letter'
        return (f'<figure class="card {r.group}" tabindex="0" data-en="{Esc(english)}" data-ru="{Esc(r.shown)}" '
                f'data-label="{label}"><img loading="lazy" src="img/{r.file}" alt="{label}, photo with faces blurred">'
                f'<figcaption>{text}</figcaption></figure>')

    def Strip(group, title, note):
        cards = ''.join(Card(r) for r in items[items.group.eq(group)].itertuples())
        return (f'<div class="strip-head"><h3>{title}</h3><span class="count">{note}</span>'
                f'<span class="arrows"><button aria-label="Back" data-dir="-1">←</button>'
                f'<button aria-label="Forward" data-dir="1">→</button></span></div>'
                f'<div class="strip" data-strip="{group}">{cards}</div>')

    def Quotes(examples):
        # сначала английский перевод, под ним русский оригинал; найденное слово выделено в обоих
        return ''.join(
            '<blockquote>' + (f'<p class="en">{Rich(translations[x])}</p>' if x in translations else '')
            + f'<p class="ru" lang="ru">{Rich(x)}</p></blockquote>' for x in examples)

    def Row(cls, en, ru, value, scale, examples):
        return (f'<details class="item {cls}"><summary><span class="name"><b>{Esc(en)}</b> '
                f'<span lang="ru">{Esc(ru)}</span></span>'
                f'<span class="bars"><span class="row">{Bar(value, scale, "letters")}'
                f'<span class="val">{Pct(value)}</span></span></span></summary>'
                f'<div class="examples">{Quotes(examples)}</div></details>')

    n_child_cards = int(items.group.eq('child').sum())
    n_soldier_cards = int(items.group.eq('soldier').sum())
    scale = max(w['n'] for w in words) / n_child
    word_rows = ''.join(Row('word', w['en'], w['ru'], w['n'] / n_child, scale, w['examples']) for w in words)
    scale = max(e['share_letters'] for e in emotions)
    emotion_rows = ''.join(Row('emotion', e['en'], e['emotion'], e['share_letters'], scale, e['examples'])
                           for e in emotions)

    s = stats
    return f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Letter to a Soldier</title>
<link rel="stylesheet" href="style.css"></head>
<body>
<header class="hero">
  <h1>Letter to a Soldier</h1>
  <p class="lead">“Letter to a Soldier” (<i>Письмо солдату</i>) is a campaign that has run in Russian schools and kindergartens
  since 2022. Pupils write letters and make cards for soldiers fighting in the war against Ukraine. The school sends them to the front,
  often together with humanitarian aid, and reports on it in its VK group with photos of the letters.</p>
  <p class="lead">We found these photos among 945,000 images in school VK posts, read the handwriting with a vision-language model
  and looked at what the children write.</p>
  <dl class="numbers">
    <div><dt>{s["letters_child"]:,}</dt><dd>children’s letters read</dd></div>
    <div><dt>{s["letters_soldier"]}</dt><dd>replies from soldiers</dd></div>
    <div><dt>{s["posts"]:,}</dt><dd>school posts they come from</dd></div>
  </dl>
</header>

<main>
<section id="method">
  <details class="method"><summary><h2>Method</h2></summary>
  <ol class="steps">
    <li><b>Posts about letters.</b> {FUNNEL["posts"]:,} posts of the final dataset (992k war-related posts of
    schools, kindergartens and colleges) mention letters or postcards to soldiers; they have {FUNNEL["photos"]:,} photos.</li>
    <li><b>CLIP pre-filter.</b> Every photo already has a MetaCLIP 2 vector. Score =
    similarity to descriptions of a handwritten letter minus similarity to “children at desks”, “a group photo”…
    A hand check of score bands set the threshold to the top 1%: {FUNNEL["clip"]:,} photos from {FUNNEL["clip_posts"]:,} posts.</li>
    <li><b>Piles out.</b> On photos of 15–80 letters shot from afar the model “reads” an invented template letter.
    A second CLIP score (“a pile of many letters” vs “a single letter”) drops {FUNNEL["piles"]:,} such photos.</li>
    <li><b>Two readings.</b> Qwen3-VL-32B reads each photo whole, then its upscaled top and bottom halves.
    A word is kept only inside a run of ≥ 3 words found in both readings, which removes most invented text.
    {s["photos"]:,} photos were read.</li>
    <li><b>Genre and emotions.</b> Qwen2.5-32B separates letters from school essays and dictations
    ({s["letters"]:,} letters), tells whether the author is a child, an adult or a soldier, and lists the emotions the
    author names about themselves (“we are proud of you” → pride).</li>
    <li class="todo"><b>Hand check (next).</b> A random sample of letters will be compared with their photos by
    hand: how many checked fragments are fully right, slightly misread, or have a word replaced by a plausible one
    that changes the meaning.</li>
  </ol>
  </details>
</section>

<section id="gallery">
  <h2>Gallery</h2>
  {Strip('child', 'Children’s letters', f'{n_child_cards} random letters')}
  {Strip('soldier', 'Soldiers’ replies', f'{n_soldier_cards} random replies')}
</section>

<section id="words">
  <h2>What words children use</h2>
  <img class="cloud" src="wordcloud.png" alt="Word cloud of children’s letters: soldier, wish, victory, home, motherland…">
  {word_rows}
</section>

<section id="emotions">
  <h2>Emotions children name in their letters</h2>
  {emotion_rows}
</section>
</main>

<dialog id="viewer"><form method="dialog"><button aria-label="Close">×</button></form>
<img alt=""><div class="text"><p class="en"></p><p class="ru" lang="ru"></p></div></dialog>
<script>
document.querySelectorAll('.arrows button').forEach(b => b.addEventListener('click', () => {{
  const strip = b.closest('.strip-head').nextElementSibling;
  strip.scrollBy({{left: Number(b.dataset.dir) * strip.clientWidth * 0.9, behavior: 'smooth'}});
}}));
const viewer = document.getElementById('viewer');
function open_(card) {{
  viewer.querySelector('img').src = card.querySelector('img').src;
  viewer.querySelector('img').alt = card.dataset.label;
  viewer.querySelector('.text .en').textContent = card.dataset.en;
  viewer.querySelector('.text .ru').textContent = card.dataset.ru;
  viewer.showModal();
}}
document.querySelectorAll('.card').forEach(c => {{
  c.addEventListener('click', () => open_(c));
  c.addEventListener('keydown', e => {{ if (e.key === 'Enter') open_(c); }});
}});
viewer.addEventListener('click', e => {{ if (e.target === viewer) viewer.close(); }});
</script>
</body></html>
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--refresh', action='store_true', help='скачать фото галереи заново')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    v, letters = Letters()
    child = letters[letters.author.eq('child')]
    stats = {'photos': len(v), 'letters': len(letters), 'letters_child': len(child),
             'letters_soldier': int(letters.author.eq('soldier').sum()), 'posts': child.event_id.nunique(),
             'words': int(child.words.sum()), 'date': pd.Timestamp.today().strftime('%Y-%m-%d')}
    items = Gallery(letters, args.refresh)
    df, sources, n_child = WordCloudImage(letters)
    emotions, used = EmotionTable(letters)
    words = WordExamples(letters, df, sources, used)
    path = RESULTS / 'translations_en.json'
    translations = json.loads(path.read_text()) if path.exists() else {}
    missing = [x for e in emotions + words for x in e['examples'] if x not in translations]
    (OUT / 'examples_to_translate.json').write_text(json.dumps(missing, ensure_ascii=False, indent=1))
    # переводы писем галереи: {photo_id: английский текст}; без перевода под фото — русский текст
    path = RESULTS / 'gallery_en.json'
    gallery_en = json.loads(path.read_text()) if path.exists() else {}
    todo = {r.photo_id: r.shown for r in items.itertuples() if r.photo_id not in gallery_en}
    (OUT / 'gallery_to_translate.json').write_text(json.dumps(todo, ensure_ascii=False, indent=1))

    shutil.copy(HERE / 'style.css', OUT / 'style.css')
    (OUT / 'index.html').write_text(Page(stats, items, words, n_child, emotions, translations, gallery_en))
    print(f'{OUT / "index.html"}: галерея {len(items)} фото, эмоций {len(emotions)}, '
          f'примеров без перевода {len(missing)}, писем без перевода {len(todo)}')


if __name__ == '__main__':
    main()

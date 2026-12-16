"""Страница для ручной проверки пилота: фото, расшифровка VLM и поля для разметки.

Страница открывается локально в браузере; фото грузятся по ссылкам VK (лица не размыты — страница только для
разметки, не публиковать). Тип фото по мнению модели и оценка CLIP не показываются, чтобы не влиять на разметку.
Разметка сохраняется в браузере (localStorage), кнопка «Скачать CSV» выгружает её в labels.csv для evaluate.py.

Поля:
    letter    yes — главное на фото письмо или открытка с текстом; no — нет
    readable  full / partial / none — можешь ли ты сама прочитать текст (только если letter = yes)
    quality   2 — расшифровка верна (мелкие ошибки не в счёт); 1 — частично: смысл верен, но есть пропуски
              или ошибки; 0 — неверна или выдумана (только если модель что-то расшифровала)

    .venv/bin/python rag_tool/letters/review.py --dir data/letters/pilot --tag qwen3vl8b
        -> data/letters/pilot/review_qwen3vl8b.html
"""
import argparse
import html
import json
import os

import pandas as pd

PAGE = """<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><title>Письма: проверка ({tag})</title>
<style>
body {{ font: 15px/1.45 -apple-system, sans-serif; margin: 0 auto; max-width: 1300px; padding: 16px; color: #222 }}
header {{ position: sticky; top: 0; background: #fff; padding: 8px 0; border-bottom: 1px solid #ddd; z-index: 1 }}
.card {{ display: grid; grid-template-columns: 560px 1fr; gap: 20px; padding: 18px 0; border-bottom: 1px solid #eee }}
.card img {{ max-width: 560px; max-height: 720px; cursor: zoom-in }}
pre {{ white-space: pre-wrap; background: #f6f6f4; padding: 10px; font: 14px/1.4 Menlo, monospace; margin: 6px 0 }}
.empty {{ color: #888 }}
fieldset {{ border: 0; padding: 4px 0; margin: 0 }}
legend {{ font-weight: 600; padding: 0 }}
label {{ margin-right: 14px }}
.done {{ background: #f3faf3 }}
input[type=text] {{ width: 95% }}
</style></head><body>
<header><b>Письма солдатам: проверка расшифровки</b> · модель {tag} · размечено <span id="count">0</span>
из {n} · <button onclick="save()">Скачать CSV</button>
<details><summary>Как размечать</summary>
<p><b>Письмо на фото?</b> «да» — главное на фото письмо или открытка с текстом (даже если текст не читается);
«нет» — дети, класс, коробки, письма мелко на заднем плане.<br>
<b>Можешь прочитать текст?</b> (если письмо) — полностью / частично / нет; фото открывается крупно по клику.<br>
<b>Расшифровка</b> (если модель что-то написала) — 2: верна, мелкие ошибки не в счёт; 1: частично — смысл
верен, но есть пропуски или ошибки; 0: неверна или выдумана.</p></details></header>
{cards}
<script>
const KEY = 'letters_{tag}', FIELDS = ['letter', 'readable', 'quality', 'note'];
const labels = JSON.parse(localStorage.getItem(KEY) || '{{}}');
function done(card) {{
  const l = labels[card.dataset.id] || {{}};
  return l.letter === 'no' || (l.letter === 'yes' && l.readable && (card.dataset.text === '0' || l.quality));
}}
function refresh() {{
  let n = 0;
  document.querySelectorAll('.card').forEach(c => {{ const d = Boolean(done(c)); c.classList.toggle('done', d); n += d; }});
  document.getElementById('count').textContent = n;
}}
document.querySelectorAll('.card').forEach(card => {{
  const id = card.dataset.id, l = labels[id] || {{}};
  card.querySelectorAll('input').forEach(input => {{
    const f = input.name.split(':')[0];
    if (input.type === 'radio') input.checked = l[f] === input.value; else input.value = l[f] || '';
    input.addEventListener(input.type === 'radio' ? 'change' : 'input', () => {{
      labels[id] = labels[id] || {{}}; labels[id][f] = input.value;
      localStorage.setItem(KEY, JSON.stringify(labels)); refresh();
    }});
  }});
}});
function save() {{
  const q = s => '"' + String(s ?? '').replace(/"/g, '""') + '"';
  const rows = ['n,photo_id,' + FIELDS.join(',')];
  document.querySelectorAll('.card').forEach(c => {{
    const l = labels[c.dataset.id] || {{}};
    rows.push([c.dataset.n, c.dataset.id, ...FIELDS.map(f => l[f])].map(q).join(','));
  }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([rows.join('\\n') + '\\n'], {{type: 'text/csv'}}));
  a.download = 'labels_{tag}.csv'; a.click();
}}
refresh();
</script></body></html>
"""

CARD = """<div class="card" data-id="{id}" data-n="{n}" data-text="{has_text}">
<div><a href="{url}" target="_blank"><img loading="lazy" src="{url}"></a></div>
<div><b>№ {n}</b> · <a href="https://vk.com/wall{event_id}" target="_blank">пост</a>
<fieldset><legend>Письмо на фото?</legend>{letter}</fieldset>
<fieldset><legend>Можешь прочитать текст?</legend>{readable}</fieldset>
<div>Расшифровка модели:</div>{text}
<fieldset><legend>Расшифровка</legend>{quality}</fieldset>
<input type="text" name="note:{id}" placeholder="заметка">
</div></div>"""


def Radios(field, photo_id, options, disabled=False):
    off = ' disabled' if disabled else ''
    return ''.join(f'<label><input type="radio" name="{field}:{photo_id}" value="{v}"{off}> {t}</label>'
                   for v, t in options)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dir', required=True, help='папка пилота: sample.csv и transcripts_TAG.jsonl')
    parser.add_argument('--tag', required=True)
    args = parser.parse_args()

    sample = pd.read_csv(os.path.join(args.dir, 'sample.csv'))
    with open(os.path.join(args.dir, f'transcripts_{args.tag}.jsonl')) as f:
        results = {r['photo_id']: r for r in map(json.loads, f) if r.get('error') is None}
    cards = []
    for row in sample.itertuples():
        if row.photo_id not in results:
            continue   # фото не скачалось
        text = (results[row.photo_id].get('text') or '').strip()
        cards.append(CARD.format(
            id=row.photo_id, n=row.n, event_id=row.event_id, url=html.escape(row.url), has_text=int(bool(text)),
            letter=Radios('letter', row.photo_id, [('yes', 'да'), ('no', 'нет')]),
            readable=Radios('readable', row.photo_id, [('full', 'полностью'), ('partial', 'частично'),
                                                       ('none', 'нет')]),
            text=f'<pre>{html.escape(text)}</pre>' if text else '<pre class="empty">(пусто)</pre>',
            quality=Radios('quality', row.photo_id, [('2', '2 верна'), ('1', '1 частично'), ('0', '0 неверна')],
                           disabled=not text)))
    path = os.path.join(args.dir, f'review_{args.tag}.html')
    with open(path, 'w') as f:
        f.write(PAGE.format(tag=args.tag, n=len(cards), cards='\n'.join(cards)))
    print(f'{len(cards)} фото -> {path}')


if __name__ == '__main__':
    main()

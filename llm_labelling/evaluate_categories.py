"""Метрики качества LLM-разметки категорий ивентов против ручной разметки.

Задача multi-label: у поста может быть несколько категорий ("1,3").
Поэтому помимо строгого совпадения считаем метрики с частичным зачётом:
  - exact match        — множества категорий совпали полностью
  - Jaccard (samples)  — |gold ∩ pred| / |gold ∪ pred|, усреднено по постам
  - P/R/F1 (samples)   — precision/recall/F1 для каждого поста, усреднено
  - micro / macro P/R/F1 и per-class отчёт — по каждой категории отдельно
  - Hamming loss       — доля ошибочных (пост, категория) решений

Пример: gold = {1,3}, pred = {1} -> exact = 0, jaccard = 0.5,
        precision = 1.0, recall = 0.5, f1 = 0.67 (частично верно).

Запуск: python llm_labelling/evaluate_categories.py
"""
from pathlib import Path
import glob

import pandas as pd
from sklearn.metrics import classification_report, hamming_loss
from sklearn.preprocessing import MultiLabelBinarizer

ROOT = Path(__file__).resolve().parents[1]
GOLD_PATH = ROOT / 'data/annotation/categories_manual.csv'
LLM_GLOB = str(ROOT / 'data/events/topics/llm_topics_*.csv')
OUT_PATH = ROOT / 'data/annotation/categories_llm_vs_manual.csv'

CATEGORY_NAMES = {
    1: 'Подарки солдатам',
    2: 'Сети/свечи/душ',
    3: 'Сбор гумпомощи',
    4: 'Встреча с ветеранами СВО',
    5: 'Музеи и выставки',
    6: 'Концерты',
    7: 'Уроки/классные часы/вечера памяти',
    8: 'Другое',
}


def to_set(value):
    if pd.isna(value) or str(value).strip() == '':
        return frozenset()
    return frozenset(int(x) for x in str(value).replace(' ', '').split(',') if x)


FOCUS_CATEGORIES = [1, 2]


def report_category(df, k):
    """Бинарные метрики для одной категории: есть ли k в разметке поста.
    Пост с ручной разметкой '1,3' и ответом LLM '1' по категории 1 считается верным."""
    g = df['gold'].map(lambda s: k in s)
    p = df['pred'].map(lambda s: k in s)
    tp, fp = (g & p).sum(), (~g & p).sum()
    fn, tn = (g & ~p).sum(), (~g & ~p).sum()
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    print(f'=== Категория {k}. {CATEGORY_NAMES[k]} ===')
    print(f'  Accuracy:  {(tp + tn) / len(df):.3f}')
    print(f'  Precision: {prec:.3f}   (из {tp + fp} постов, где LLM поставила {k}, верно {tp})')
    print(f'  Recall:    {rec:.3f}   (из {tp + fn} постов с {k} в ручной разметке LLM нашла {tp})')
    print(f'  F1:        {f1:.3f}')
    print(f'  TP={tp} FP={fp} FN={fn} TN={tn}')
    # что LLM ответила на посты, где у человека есть категория k
    sub = df[g]
    print(f'  Посты с {k} в ручной разметке ({len(sub)}): '
          + ', '.join(f'{v} {(sub["verdict"] == v).sum()}' for v in ['верно', 'частично', 'неверно']))
    print(f'  Exact match {sub["exact"].mean():.3f}, Jaccard {sub["jaccard"].mean():.3f}, '
          f'F1 по постам {sub["f1"].mean():.3f}')
    errs = pd.concat([sub[sub['verdict'] != 'верно'], df[~g & p]])
    pairs = (errs['markup'] + ' → ' + errs['category_ids'].fillna('—')).value_counts()
    print('  Ошибки (ручная → LLM): ' + ', '.join(f'{i}: {c}' for i, c in pairs.items()) + '\n')


def main():
    gold = pd.read_csv(GOLD_PATH, dtype=str)
    llm = pd.concat([pd.read_csv(f, dtype=str, usecols=['id', 'category_ids', 'llm_response_topic'])
                     for f in glob.glob(LLM_GLOB)])
    llm = llm.drop_duplicates('id')

    df = gold.merge(llm, on='id', how='left')
    missing = df['category_ids'].isna() & df['llm_response_topic'].isna()
    if missing.any():
        print(f'Нет в LLM-выдаче: {missing.sum()} постов — исключены')
        df = df[~missing]

    df['gold'] = df['markup'].map(to_set)
    df['pred'] = df['category_ids'].map(to_set)

    inter = df.apply(lambda r: len(r.gold & r.pred), axis=1)
    union = df.apply(lambda r: len(r.gold | r.pred), axis=1)
    n_pred = df['pred'].map(len)
    n_gold = df['gold'].map(len)

    df['exact'] = df['gold'] == df['pred']
    df['jaccard'] = inter / union.where(union > 0, 1)
    df['precision'] = inter / n_pred.where(n_pred > 0, 1)
    df['recall'] = inter / n_gold.where(n_gold > 0, 1)
    pr = df['precision'] + df['recall']
    df['f1'] = (2 * df['precision'] * df['recall'] / pr.where(pr > 0, 1))
    df['verdict'] = 'неверно'
    df.loc[inter > 0, 'verdict'] = 'частично'
    df.loc[df['exact'], 'verdict'] = 'верно'

    n = len(df)
    print(f'Постов в оценке: {n}')
    print(f"  из них с несколькими категориями (ручн.): {(n_gold > 1).sum()}, (LLM): {(n_pred > 1).sum()}\n")

    print('Вердикт по постам:')
    for v in ['верно', 'частично', 'неверно']:
        c = (df['verdict'] == v).sum()
        print(f'  {v:9s} {c:4d}  ({c / n:.1%})')

    # частично — в какую сторону
    part = df[df['verdict'] == 'частично']
    if len(part):
        under = (part['pred'] < part['gold']).sum()   # LLM нашла подмножество
        over = (part['pred'] > part['gold']).sum()    # LLM добавила лишнее
        print(f'    частично: LLM недоразметила {under}, переразметила {over}, '
              f'и то и другое {len(part) - under - over}')

    print('\nСводные метрики (усреднение по постам):')
    print(f"  Exact match (subset accuracy): {df['exact'].mean():.3f}")
    print(f"  Jaccard:                       {df['jaccard'].mean():.3f}")
    print(f"  Precision:                     {df['precision'].mean():.3f}")
    print(f"  Recall:                        {df['recall'].mean():.3f}")
    print(f"  F1:                            {df['f1'].mean():.3f}")

    labels = sorted(CATEGORY_NAMES)
    mlb = MultiLabelBinarizer(classes=labels)
    y_true = mlb.fit_transform(df['gold'])
    y_pred = mlb.transform(df['pred'])
    print(f'  Hamming loss:                  {hamming_loss(y_true, y_pred):.3f}')

    print('\nПо категориям (каждая категория — отдельная бинарная задача):')
    names = [f'{k}. {CATEGORY_NAMES[k]}' for k in labels]
    print(classification_report(y_true, y_pred, target_names=names, digits=3, zero_division=0))

    # первичная (единственная) категория — для сопоставимости с обычной accuracy
    single = df[(n_gold == 1) & (n_pred == 1)]
    if len(single):
        print('Матрица ошибок для постов с одной категорией и у человека, и у LLM '
              f'({len(single)} постов; строки — ручная, столбцы — LLM):')
        cm = pd.crosstab(single['gold'].map(lambda s: next(iter(s))),
                         single['pred'].map(lambda s: next(iter(s))),
                         rownames=['gold'], colnames=['llm'])
        print(cm.to_string(), '\n')

    for k in FOCUS_CATEGORIES:
        report_category(df, k)

    out = df[['id', 'markup', 'category_ids', 'llm_response_topic', 'verdict',
              'jaccard', 'precision', 'recall', 'f1']]
    out.to_csv(OUT_PATH, index=False)
    print(f'Попостовое сравнение сохранено: {OUT_PATH.relative_to(ROOT)}')


if __name__ == '__main__':
    main()

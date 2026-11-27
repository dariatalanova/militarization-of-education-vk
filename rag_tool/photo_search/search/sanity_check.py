"""
Проверка эмбеддингов фото русскими запросами (подход A: запрос как есть).

Для каждого запроса из CSV считается текстовый вектор MetaCLIP 2 и ищутся
top-k ближайших фото среди готовых шардов. Результат:
- results.csv: query, rank, score, photo_id, owner_id, post_id, category_ids;
- summary.csv: для запросов с ожидаемым форматом — доля top-k фото из постов
  этого формата и та же доля во всей выборке (случайный уровень). Метки формата
  стоят на посте, а не на фото, поэтому это грубый ориентир, а не точность;
- index.html: миниатюры top-k (картинки грузятся по ссылкам VK).
  На фото дети: страницу смотреть только локально, никуда не публиковать.

Пример:
    python sanity_check.py --emb /scratch/$USER/embeddings/metaclip2_h378_pilot3000 \
        --queries rag_tool/photo_search/queries/sanity_queries.csv \
        --out /scratch/$USER/photo_search/sanity_pilot3000
"""
import argparse
import glob
import html
import os

import numpy as np
import pandas as pd
import torch

MODEL = "facebook/metaclip-2-worldwide-huge-378"


def load_index(emb_dir):
    """Все шарды в одну матрицу + manifest для ссылок и форматов."""
    vecs, ids = [], []
    for f in sorted(glob.glob(os.path.join(emb_dir, "**", "ids_*.csv"), recursive=True)):
        name = os.path.basename(f)[4:9]
        ids.append(pd.read_csv(f)["photo_id"])
        vecs.append(np.load(os.path.join(os.path.dirname(f), f"emb_{name}.npy")))
    ids = pd.concat(ids, ignore_index=True)
    vecs = np.concatenate(vecs).astype(np.float32)
    manifest = pd.read_csv(os.path.join(emb_dir, "manifest.csv"))
    meta = manifest.drop_duplicates("photo_id").set_index("photo_id").loc[ids].reset_index()
    return vecs, meta


@torch.no_grad()
def encode_text(queries, device):
    from transformers import AutoTokenizer, MetaClip2Model
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = MetaClip2Model.from_pretrained(MODEL, dtype=dtype).to(device).eval()
    tok = AutoTokenizer.from_pretrained(MODEL)
    batch = tok(queries, padding="max_length", truncation=True, max_length=77,
                return_tensors="pt").to(device)
    feats = model.get_text_features(**batch)
    if not torch.is_tensor(feats):  # в новых transformers возвращается объект
        feats = feats.pooler_output
    return torch.nn.functional.normalize(feats.float(), dim=-1).cpu().numpy()


def has_format(cats, f):
    return f in str(cats).split(",")


def write_html(res, path, k):
    parts = ["<!doctype html><meta charset='utf-8'><title>Sanity check</title>",
             "<style>body{font-family:sans-serif;margin:16px}"
             ".row{display:flex;flex-wrap:wrap;gap:6px}"
             ".c{width:180px;font-size:11px}.c img{width:180px;height:135px;object-fit:cover}"
             ".hit{outline:3px solid #2a9d4b}</style>",
             "<p>Локальная страница: на фото дети, не публиковать. "
             "Зелёная рамка — пост этого фото имеет ожидаемый формат.</p>"]
    for q, g in res.groupby("query", sort=False):
        fmt = g["format"].iloc[0]
        parts.append(f"<h3>{html.escape(q)}"
                     f"{' — формат ' + str(fmt) if fmt else ''}</h3><div class='row'>")
        for r in g.itertuples():
            cls = " class='hit'" if r.hit else ""
            link = f"https://vk.com/wall{r.owner_id}_{r.post_id}"
            parts.append(f"<div class='c'><a href='{link}' target='_blank'>"
                         f"<img loading='lazy'{cls} src='{html.escape(r.url_604)}'></a>"
                         f"<br>#{r.rank} {r.score:.3f} · ф. {html.escape(str(r.category_ids))}</div>")
        parts.append("</div>")
    with open(path, "w") as f:
        f.write("\n".join(parts))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--emb", required=True, help="папка с шардами эмбеддингов")
    p.add_argument("--queries", required=True, help="CSV: query, format (может быть пустым)")
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=20)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    vecs, meta = load_index(args.emb)
    qs = pd.read_csv(args.queries, dtype={"format": str}).fillna({"format": ""})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"фото в индексе: {len(vecs)}, запросов: {len(qs)}, устройство: {device}")
    qv = encode_text(qs["query"].tolist(), device)
    scores = qv @ vecs.T

    rows, summary = [], []
    for i, q in qs.iterrows():
        top = np.argsort(-scores[i])[:args.k]
        for rank, j in enumerate(top, 1):
            m = meta.iloc[j]
            rows.append({"query": q["query"], "format": q["format"], "rank": rank,
                         "score": float(scores[i, j]), "photo_id": m.photo_id,
                         "owner_id": m.owner_id, "post_id": m.post_id,
                         "category_ids": m.category_ids, "url_604": m.url_604,
                         "hit": bool(q["format"]) and has_format(m.category_ids, q["format"])})
        if q["format"]:
            hits = sum(r["hit"] for r in rows[-args.k:])
            base = meta["category_ids"].apply(has_format, f=q["format"]).mean()
            summary.append({"query": q["query"], "format": q["format"],
                            f"share_top{args.k}": hits / args.k, "share_all": round(base, 3)})

    res = pd.DataFrame(rows)
    res.drop(columns="url_604").to_csv(os.path.join(args.out, "results.csv"), index=False)
    summ = pd.DataFrame(summary)
    summ.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    write_html(res, os.path.join(args.out, "index.html"), args.k)
    print(summ.to_string(index=False))
    print(res.groupby("query", sort=False)["score"].agg(["max", "min"]).round(3).to_string())


if __name__ == "__main__":
    main()

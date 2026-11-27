"""
Склейка шардов эмбеддингов в один файл.

embed_photos.py пишет эмбеддинги шардами: OUT/part_II/emb_XXXXX.npy (float16, N x D,
L2-нормированы) + ids_XXXXX.csv (photo_id в том же порядке). Этот скрипт собирает их в:

- embeddings.npy — одна матрица float16 (N x D), строка i = фото i из photos.csv;
- photos.csv     — row, photo_id, owner_id, post_id, photo_n, category_ids
                   (метаданные из manifest.csv; ссылки на фото не копируются,
                   они есть в manifest.csv и data/photos/photos.csv).

Матрица пишется через memmap, поэтому памяти нужно немного больше размера
manifest.csv, а не всей матрицы. Порядок строк: части по возрастанию, внутри части
шарды по возрастанию. Повторы photo_id (если шард пересчитывался) отбрасываются.

Запуск:
    python rag_tool/photo_search/index/merge_shards.py \
        --src /scratch/$USER/embeddings/metaclip2_h378_full
"""
import argparse
import glob
import logging
import os

import numpy as np
import pandas as pd

logging.basicConfig(format="%(asctime)s %(message)s", datefmt="%H:%M:%S", level=logging.INFO)
log = logging.getLogger(__name__)


def list_shards(src):
    # шарды в папке и в подпапках part_II, в стабильном порядке
    ids = sorted(glob.glob(os.path.join(src, "ids_*.csv")) +
                 glob.glob(os.path.join(src, "part_*", "ids_*.csv")))
    pairs = []
    for ids_path in ids:
        emb_path = ids_path.replace("ids_", "emb_").replace(".csv", ".npy")
        if not os.path.exists(emb_path):
            raise FileNotFoundError(f"нет пары для {ids_path}")
        pairs.append((ids_path, emb_path))
    return pairs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="папка прогона (manifest.csv + part_*/)")
    p.add_argument("--out", help="куда писать (по умолчанию SRC/merged)")
    args = p.parse_args()
    out = args.out or os.path.join(args.src, "merged")
    os.makedirs(out, exist_ok=True)

    pairs = list_shards(args.src)
    log.info("шардов: %d", len(pairs))

    # проход 1: только id, чтобы узнать размер и убрать повторы
    ids, keep = [], []
    seen = set()
    for ids_path, _ in pairs:
        s = pd.read_csv(ids_path)["photo_id"].astype(str).tolist()
        mask = [pid not in seen for pid in s]
        seen.update(s)
        ids.extend(pid for pid, m in zip(s, mask) if m)
        keep.append(np.array(mask))
    n = len(ids)
    dup = sum(len(k) for k in keep) - n
    dim = np.load(pairs[0][1], mmap_mode="r").shape[1]
    log.info("фото: %d (повторов отброшено: %d), размерность %d", n, dup, dim)

    # проход 2: матрица через memmap
    emb_path = os.path.join(out, "embeddings.npy")
    tmp = emb_path + ".tmp.npy"
    mat = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(n, dim))
    row = 0
    for i, ((ids_path, e_path), mask) in enumerate(zip(pairs, keep)):
        e = np.load(e_path)
        if len(e) != len(mask):
            raise ValueError(f"{e_path}: {len(e)} векторов, а id {len(mask)}")
        e = e[mask]
        mat[row:row + len(e)] = e
        row += len(e)
        if (i + 1) % 500 == 0:
            log.info("шард %d/%d, строк %d", i + 1, len(pairs), row)
    assert row == n
    mat.flush()

    # проверка нормы на случайной выборке
    rng = np.random.default_rng(0)
    sample = mat[np.sort(rng.choice(n, size=min(n, 100_000), replace=False))].astype(np.float32)
    norms = np.linalg.norm(sample, axis=1)
    log.info("норма векторов (выборка): min %.4f, max %.4f; NaN: %d",
             norms.min(), norms.max(), int(np.isnan(sample).any(axis=1).sum()))
    del mat
    os.replace(tmp, emb_path)

    # метаданные из manifest в порядке строк матрицы
    manifest = pd.read_csv(os.path.join(args.src, "manifest.csv"),
                           usecols=["photo_id", "owner_id", "post_id", "photo_n", "category_ids"],
                           dtype={"photo_id": str, "category_ids": str})
    meta = pd.DataFrame({"row": np.arange(n), "photo_id": ids}).merge(
        manifest, on="photo_id", how="left", validate="one_to_one")
    missing = meta["post_id"].isna().sum()
    if missing:
        log.warning("нет в manifest: %d фото", missing)
    meta = meta.sort_values("row")
    meta.to_csv(os.path.join(out, "photos.csv"), index=False)

    log.info("готово: %s (%.1f ГБ), photos.csv: %d строк, постов %d",
             emb_path, os.path.getsize(emb_path) / 1e9, len(meta), len(meta[["owner_id", "post_id"]].drop_duplicates()))


if __name__ == "__main__":
    main()

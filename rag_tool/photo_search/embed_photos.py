"""
Эмбеддинги фото постов-событий моделью MetaCLIP 2 (worldwide, ViT-H/14, 378 px).

Фото не сохраняются на диск: скачиваются в память по url_604, прогоняются через
модель на GPU и выбрасываются. Сохраняются только photo_id и нормированный вектор.

Шаги:
1. manifest.csv: список фото для обработки. Берутся только фото постов из
   events.csv.gz (финальный датасет). С --n N делается выборка: поровну постов
   на каждый формат события (1–8), по одному случайному фото с поста.
   С --n 0 берутся все фото. Если manifest.csv уже есть, он используется как есть.
2. Шарды: emb_XXXXX.npy (float16, N x 1024) + ids_XXXXX.csv (photo_id в том же
   порядке). Ошибки скачивания пишутся в failed.csv.

Скрипт можно прервать и запустить снова с теми же аргументами: готовые шарды
и неудачные фото пропускаются, работа продолжается с того же места.

Полный прогон делится на части для параллельных задач (Slurm array):
--manifest-only строит manifest.csv один раз, затем задача с --part I --parts K
берёт каждую K-ю строку manifest (начиная с I) и пишет шарды в OUT/part_II/.

Пример:
    python embed_photos.py --n 3000 --out /scratch/$USER/embeddings/pilot_3000 \
        --events /scratch/$USER/final/events.csv.gz \
        --photos /scratch/$USER/photos/photos.csv \
        --status /scratch/$USER/photos/posts_status.csv
"""
import argparse
import glob
import io
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import torch
from PIL import Image

MODEL = "facebook/metaclip-2-worldwide-huge-378"
KEYS = ["owner_id", "post_id"]
N_FORMATS = 8

log = logging.getLogger("embed_photos")


# ---------- 1. Список фото ----------

def write_csv_atomic(df, path):
    # пишем во временный файл и переименовываем, чтобы обрыв не оставил битый файл
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def sample_posts(events, n, seed):
    """Поровну постов на каждый формат 1–8; пост с несколькими форматами
    может попасть в любой из них, но берётся только один раз."""
    rng = np.random.default_rng(seed)
    fmts = events["category_ids"].fillna("").astype(str).str.split(",")
    per_fmt = n // N_FORMATS
    chosen = set()
    for f in range(1, N_FORMATS + 1):
        idx = np.flatnonzero(fmts.apply(lambda x: str(f) in x).to_numpy())
        idx = np.array([i for i in idx if i not in chosen])
        take = rng.choice(idx, size=min(per_fmt, len(idx)), replace=False)
        chosen.update(take.tolist())
        log.info("формат %d: постов-кандидатов %d, взято %d", f, len(idx), len(take))
    # остаток (если n не делится на 8 или в формате мало постов) — из всех постов
    rest = np.array([i for i in range(len(events)) if i not in chosen])
    extra = n - len(chosen)
    if extra > 0:
        chosen.update(rng.choice(rest, size=extra, replace=False).tolist())
    return events.iloc[sorted(chosen)]


def build_manifest(args, path):
    log.info("читаю события и статусы постов")
    events = pd.read_csv(args.events, usecols=KEYS + ["category_ids"])
    status = pd.read_csv(args.status, usecols=KEYS + ["n_photos"])
    events = events.merge(status, on=KEYS, how="left")
    events = events[events["n_photos"].fillna(0) > 0].reset_index(drop=True)
    log.info("постов-событий с фото: %d", len(events))

    if args.n > 0:
        posts = sample_posts(events, args.n, args.seed)
    else:
        posts = events
    posts = posts[KEYS + ["category_ids"]]

    log.info("ищу фото выбранных постов в %s", args.photos)
    cols = KEYS + ["photo_n", "photo_id", "url", "url_604"]
    parts = []
    for chunk in pd.read_csv(args.photos, usecols=cols, chunksize=1_000_000):
        parts.append(chunk.merge(posts, on=KEYS, how="inner"))
    photos = pd.concat(parts, ignore_index=True)

    if args.n > 0:
        # одно случайное фото с поста — так выборка разнообразнее
        photos = photos.groupby(KEYS, group_keys=False).sample(n=1, random_state=args.seed)
    # одно фото может стоять в нескольких постах: вектор считаем один раз
    photos = photos.drop_duplicates("photo_id").reset_index(drop=True)
    write_csv_atomic(photos, path)
    log.info("manifest.csv: %d фото из %d постов", len(photos),
             photos[KEYS].drop_duplicates().shape[0])
    return photos


# ---------- 2. Скачивание ----------

_local = threading.local()


def session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers["User-Agent"] = "Mozilla/5.0"
    return _local.s


def download(row, retries=3):
    """Возвращает (photo_id, PIL.Image или None, текст ошибки)."""
    urls = [u for u in (row.url_604, row.url) if isinstance(u, str) and u]
    err = "нет ссылки"
    for url in urls:
        for attempt in range(retries):
            try:
                r = session().get(url, timeout=20)
                if r.status_code == 200:
                    img = Image.open(io.BytesIO(r.content)).convert("RGB")
                    return row.photo_id, img, None
                err = f"HTTP {r.status_code}"
                if r.status_code in (403, 404, 410):
                    break  # ссылка мертва, повторять бессмысленно
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"[:200]
            time.sleep(1 + attempt * 2)
    return row.photo_id, None, err


# ---------- 3. Эмбеддинги ----------

def load_model(device):
    from transformers import AutoImageProcessor, MetaClip2Model
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = MetaClip2Model.from_pretrained(MODEL, dtype=dtype).to(device).eval()
    processor = AutoImageProcessor.from_pretrained(MODEL)
    return model, processor, dtype


@torch.no_grad()
def embed(images, model, processor, dtype, device, batch_size):
    out = []
    for i in range(0, len(images), batch_size):
        px = processor(images=images[i:i + batch_size], return_tensors="pt")["pixel_values"]
        feats = model.get_image_features(pixel_values=px.to(device, dtype))
        if not torch.is_tensor(feats):  # в новых transformers возвращается объект
            feats = feats.pooler_output
        feats = torch.nn.functional.normalize(feats.float(), dim=-1)
        out.append(feats.cpu().numpy().astype(np.float16))
    return np.concatenate(out)


def done_ids(out):
    ids = set()
    for f in glob.glob(os.path.join(out, "ids_*.csv")):
        ids.update(pd.read_csv(f)["photo_id"])
    failed = os.path.join(out, "failed.csv")
    if os.path.exists(failed):
        ids.update(pd.read_csv(failed)["photo_id"])
    return ids


def next_shard(out):
    nums = [int(os.path.basename(f)[4:9]) for f in glob.glob(os.path.join(out, "ids_*.csv"))]
    return max(nums, default=-1) + 1


def run(args):
    os.makedirs(args.out, exist_ok=True)
    manifest_path = os.path.join(args.out, "manifest.csv")
    if os.path.exists(manifest_path):
        manifest = pd.read_csv(manifest_path)
        log.info("manifest.csv уже есть: %d фото", len(manifest))
    else:
        manifest = build_manifest(args, manifest_path)

    if args.manifest_only:
        return
    if args.parts > 1:
        # своя часть manifest и своя папка: части не мешают друг другу
        manifest = manifest.iloc[args.part::args.parts]
        args.out = os.path.join(args.out, f"part_{args.part:02d}")
        os.makedirs(args.out, exist_ok=True)
        log.info("часть %d из %d: %d фото", args.part, args.parts, len(manifest))

    skip = done_ids(args.out)
    todo = manifest[~manifest["photo_id"].isin(skip)]
    log.info("готово или с ошибкой: %d, осталось: %d", len(skip), len(todo))
    if todo.empty:
        log.info("всё посчитано")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("устройство: %s %s", device,
             torch.cuda.get_device_name(0) if device == "cuda" else "")
    model, processor, dtype = load_model(device)
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump({"model": MODEL, "dim": model.config.projection_dim,
                   "normalized": True, "dtype": "float16",
                   "image_url": "url_604, fallback url"}, f, indent=1)

    shards = [todo.iloc[i:i + args.shard_size] for i in range(0, len(todo), args.shard_size)]
    shard_no = next_shard(args.out)
    failed_path = os.path.join(args.out, "failed.csv")
    t_start, n_done = time.time(), 0

    with ThreadPoolExecutor(args.workers) as pool:
        # скачивание следующего шарда идёт, пока GPU считает текущий
        def start(shard):
            return [pool.submit(download, row) for row in shard.itertuples()]

        pending = start(shards[0])
        for k in range(len(shards)):
            t0 = time.time()
            results = [f.result() for f in pending]
            if k + 1 < len(shards):
                pending = start(shards[k + 1])

            ok = [(pid, img) for pid, img, err in results if img is not None]
            bad = [(pid, err) for pid, img, err in results if img is None]
            if ok:
                vecs = embed([img for _, img in ok], model, processor, dtype, device,
                             args.batch_size)
                name = f"{shard_no:05d}"
                np.save(os.path.join(args.out, f"emb_{name}.tmp.npy"), vecs)
                os.replace(os.path.join(args.out, f"emb_{name}.tmp.npy"),
                           os.path.join(args.out, f"emb_{name}.npy"))
                # ids пишем последним: шард считается готовым, только когда есть ids
                write_csv_atomic(pd.DataFrame({"photo_id": [p for p, _ in ok]}),
                                 os.path.join(args.out, f"ids_{name}.csv"))
                shard_no += 1
            if bad:
                pd.DataFrame(bad, columns=["photo_id", "error"]).to_csv(
                    failed_path, mode="a", index=False, header=not os.path.exists(failed_path))

            n_done += len(results)
            rate = n_done / (time.time() - t_start)
            log.info("шард %d/%d: ок %d, ошибок %d, %.1f с; всего %d/%d, %.1f фото/с",
                     k + 1, len(shards), len(ok), len(bad), time.time() - t0,
                     n_done, len(todo), rate)
    log.info("готово за %.1f мин", (time.time() - t_start) / 60)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--events", default="data/events/final/events.csv.gz")
    p.add_argument("--photos", default="data/photos/photos.csv")
    p.add_argument("--status", default="data/photos/posts_status.csv")
    p.add_argument("--out", required=True, help="папка для manifest, шардов и логов")
    p.add_argument("--n", type=int, default=3000, help="размер выборки фото; 0 = все фото")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shard-size", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=32, help="потоков скачивания")
    p.add_argument("--manifest-only", action="store_true", help="только построить manifest.csv")
    p.add_argument("--part", type=int, default=0, help="номер части (0..parts-1)")
    p.add_argument("--parts", type=int, default=1, help="на сколько частей делить manifest")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")
    run(args)


if __name__ == "__main__":
    main()

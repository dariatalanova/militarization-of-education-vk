"""Размытие лиц на фото перед показом: в браузер уходит только обработанная картинка, ссылка на исходное фото VK
в страницу не попадает. Если фото не скачалось или лица не удалось проверить, фото не показывается вообще.

Детектор — YuNet (opencv_zoo, лицензия MIT, models/face_detection_yunet_2023mar.onnx, 0,2 MB) в OpenCV. Фото
приводится к DETECT_SIDE по длинной стороне: в большем размере видны мелкие лица на групповых снимках. Порог
SCORE_MIN низкий: лишнее размытое пятно лучше пропущенного лица (сравнение детекторов 03.12.2026 — README).
Лицо (рамка, расширенная на MARGIN) заменяется мозаикой из нескольких клеток, восстановить его нельзя. EXIF
(координаты, модель телефона) в обработанную картинку не попадает.
"""
import io
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image, ImageOps

MODEL = Path(__file__).resolve().parent / 'models' / 'face_detection_yunet_2023mar.onnx'
DETECT_SIDE = 1280
SCORE_MIN = 0.3
# крупная (от BIG высоты по длинной стороне фото) и неуверенная (ниже BIG_SCORE) находка закрывается, только если
# лицо видно и при CHECK_SIDE: иначе детектор закрывал половину фото с окопными свечами
BIG, BIG_SCORE, CHECK_SIDE, CHECK_SCORE = 0.12, 0.6, 640, 0.5
MARGIN = 0.25    # на какую долю рамки расширить размытие с каждой стороны
CELLS = 5        # клеток мозаики по каждой стороне лица
THREADS = 8

_local = threading.local()  # детектор OpenCV нельзя вызывать из нескольких потоков сразу: у каждого потока свой


def Find(image, side):
    # один проход детектора: рамки x1, y1, x2, y2 в пикселях фото и уверенность
    if not hasattr(_local, 'detector'):
        _local.detector = cv2.FaceDetectorYN.create(str(MODEL), '', (320, 320), SCORE_MIN, 0.3, 5000)
    h, w = image.shape[:2]
    k = side / max(h, w)
    size = (max(1, round(w * k)), max(1, round(h * k)))
    _local.detector.setInputSize(size)
    _, found = _local.detector.detect(
        cv2.resize(image, size, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR))
    if found is None:
        return np.zeros((0, 5))
    return np.c_[found[:, :2] / k, (found[:, :2] + found[:, 2:4]) / k, found[:, 14]]


def Covered(boxes, others):
    # какие рамки накрыты хотя бы одной из others (расширенной на MARGIN) не меньше чем на 60%
    if not len(others):
        return np.zeros(len(boxes), bool)
    w, h = (others[:, 2] - others[:, 0]) * MARGIN, (others[:, 3] - others[:, 1]) * MARGIN
    x = np.minimum(boxes[:, None, 2], others[:, 2] + w) - np.maximum(boxes[:, None, 0], others[:, 0] - w)
    y = np.minimum(boxes[:, None, 3], others[:, 3] + h) - np.maximum(boxes[:, None, 1], others[:, 1] - h)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return (x.clip(0) * y.clip(0) / area[:, None]).max(1) >= 0.6


def Detect(image):
    """Фото (BGR) -> рамки лиц x1, y1, x2, y2 в пикселях фото."""
    boxes = Find(image, DETECT_SIDE)
    doubtful = ((boxes[:, 3] - boxes[:, 1]) / max(image.shape[:2]) >= BIG) & (boxes[:, 4] < BIG_SCORE)
    if doubtful.any():
        second = Find(image, CHECK_SIDE)
        doubtful &= ~Covered(boxes, second[second[:, 4] >= CHECK_SCORE])
    return boxes[~doubtful, :4]


def Blur(image, boxes):
    """Мозаика в овале вокруг каждой рамки."""
    result = image.copy()
    height, width = image.shape[:2]
    for x1, y1, x2, y2 in boxes:
        dx, dy = (x2 - x1) * MARGIN, (y2 - y1) * MARGIN
        left, right = max(0, int(x1 - dx)), min(width, int(np.ceil(x2 + dx)))
        top, bottom = max(0, int(y1 - dy)), min(height, int(np.ceil(y2 + dy)))
        if right - left < 1 or bottom - top < 1:
            continue
        w, h = right - left, bottom - top
        small = cv2.resize(image[top:bottom, left:right], (min(CELLS, w), min(CELLS, h)),
                           interpolation=cv2.INTER_AREA)
        mosaic = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = np.zeros((h, w), np.uint8)
        cv2.ellipse(mask, (w // 2, h // 2), ((w + 1) // 2, (h + 1) // 2), 0, 0, 360, 255, -1)
        result[top:bottom, left:right][mask > 0] = mosaic[mask > 0]
    return result


@lru_cache(maxsize=1000)  # ~80 KB на фото; ошибки не запоминаются
def Blurred(url):
    """Ссылка VK -> JPEG с размытыми лицами (байты). Ошибка загрузки или детектора — исключение."""
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(r.content))).convert('RGB')
    bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    ok, data = cv2.imencode('.jpg', Blur(bgr, Detect(bgr)), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise RuntimeError('не удалось сохранить фото')
    return data.tobytes()


def BlurAll(urls):
    """Ссылки -> {ссылка: JPEG или None, если фото нельзя показать}."""
    def Safe(url):
        try:
            return Blurred(url)
        except Exception as e:  # noqa: BLE001 — без проверки лиц фото не показывается
            print('faces', type(e).__name__, flush=True)
            return None
    urls = list(dict.fromkeys(u for u in urls if isinstance(u, str) and u))  # без ссылки — NaN
    if not urls:
        return {}
    with ThreadPoolExecutor(THREADS) as pool:
        return dict(zip(urls, pool.map(Safe, urls)))

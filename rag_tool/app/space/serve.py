"""Запуск Streamlit в Space с загрузкой моделей запросов (MetaCLIP для фото, bge-m3 для постов) сразу при старте
контейнера, а не при первом посещении.

Streamlit выполняет app.py только когда кто-то открыл страницу, поэтому без этого первый посетитель после сна
Space ждёт загрузку MetaCLIP. Здесь модель начинает грузиться в фоновом потоке того же процесса; app.py потом
импортирует тот же модуль text_encoder и получает уже загруженную модель (text_encoder.Load под замком).

    python rag_tool/app/space/serve.py [аргументы streamlit run]
"""
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'rag_tool' / 'photo_search' / 'search'))
sys.path.insert(0, str(ROOT / 'rag_tool' / 'app'))
sys.path.insert(0, str(ROOT / 'rag_tool' / 'text_search'))

import text_encoder  # noqa: E402


def Preload():
    start = time.time()
    text_encoder.Encode(['прогрев'])  # загрузка и первый проход (он медленнее следующих)
    print(f'text_encoder: готов через {time.time() - start:.1f} с после старта', flush=True)
    PreloadText()  # после MetaCLIP, в том же потоке: одновременный импорт transformers из двух потоков падает


def PreloadText():
    # bge-m3 для поиска по текстам (эксперимент 2): ~2,3 GB скачиваются из HF при каждом старте (в образ не кладутся:
    # большие слои не помещаются в память сборщика HF), потом загрузка и первый проход
    start = time.time()
    try:
        import encoder
        encoder.Encode(['прогрев'])
        print(f'encoder (bge-m3): готов через {time.time() - start:.1f} с после старта', flush=True)
    except Exception as e:  # noqa: BLE001
        print('encoder (bge-m3): не загрузился, поиск по постам не работает:', repr(e)[:300], flush=True)


def CheckFaces():
    # размытие лиц загружается только при открытии страницы: проверить сразу, чтобы сбой был виден в логах
    try:
        import cv2
        import numpy as np
        import faces
        start = time.time()
        faces.Detect(np.zeros((480, 640, 3), np.uint8))
        print(f'faces: детектор готов ({time.time() - start:.1f} с), OpenCV {cv2.__version__}', flush=True)
    except Exception as e:  # noqa: BLE001
        print('faces: детектор не работает, фото показываться не будут:', repr(e)[:300], flush=True)


threading.Thread(target=Preload, daemon=True).start()
threading.Thread(target=CheckFaces, daemon=True).start()

from streamlit.web import cli  # noqa: E402

sys.argv = ['streamlit', 'run', str(ROOT / 'rag_tool' / 'app' / 'app.py'), *sys.argv[1:]]
sys.exit(cli.main())

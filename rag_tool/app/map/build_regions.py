"""Границы регионов для карты обзора (dashboard_view.Overview): regions.geojson рядом с этим скриптом.

Источники (скачиваются заново при каждом запуске):
- 83 субъекта РФ в границах до 2014 года — click_that_hood (Code for Germany, данные CartoDB);
- Крым и Севастополь — geoBoundaries, UKR ADM1 (OpenStreetMap, лицензия ODbL): в первом источнике их нет.
Оккупированные Донецкая, Луганская, Запорожская и Херсонская области не берутся: они вне рамок проекта.

У каждого региона id — его название в базе (event_publics.region), чтобы карта соединялась с данными напрямую.
Границы упрощаются (Дуглас — Пекер, TOLERANCE градусов) и округляются, чтобы файл весил сотни килобайт, а не мегабайты.
Внешние контуры идут по часовой стрелке, дыры — против (порядок d3, которым рисует plotly): иначе регион заливается
«наизнанку», т. е. закрашивается весь мир кроме него.

    python rag_tool/app/map/build_regions.py
"""
import json
import sys
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from i18n import REGIONS_EN  # noqa: E402  (ключи — названия регионов в базе)

RUSSIA = 'https://raw.githubusercontent.com/codeforgermany/click_that_hood/main/public/data/russia.geojson'
UKRAINE_API = 'https://www.geoboundaries.org/api/current/gbOpen/UKR/ADM1/'
OUT = HERE / 'regions.geojson'
TOLERANCE = 0.03  # градусов (~2–3 км)
DIGITS = 3

DB_REGIONS = list(REGIONS_EN) + ['Республика Крым', 'город Севастополь']
# названия источника, которые не находятся по вхождению в название базы
MANUAL = {'Чувашия': 'Чувашская Республика', 'Алтай': 'Республика Алтай',
          'Autonomous Republic of Crimea': 'Республика Крым', 'Sevastopol': 'город Севастополь'}


def DbName(name):
    if name in MANUAL:
        return MANUAL[name]
    exact = [r for r in DB_REGIONS if r.casefold() == name.casefold()]
    if exact:
        return exact[0]
    found = [r for r in DB_REGIONS if name.casefold() in r.casefold()]
    if len(found) != 1:
        raise SystemExit(f'регион «{name}» не сопоставлен с базой: {found}')
    return found[0]


def Simplify(points, tolerance=TOLERANCE):
    # Дуглас — Пекер без рекурсии
    if len(points) < 3:
        return points
    keep = [False] * len(points)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        (x1, y1), (x2, y2) = points[a][:2], points[b][:2]
        dx, dy = x2 - x1, y2 - y1
        norm = (dx * dx + dy * dy) ** 0.5
        best, index = 0.0, None
        for i in range(a + 1, b):
            x, y = points[i][:2]
            d = abs(dy * x - dx * y + x2 * y1 - y2 * x1) / norm if norm else ((x - x1) ** 2 + (y - y1) ** 2) ** 0.5
            if d > best:
                best, index = d, i
        if index is not None and best > tolerance:
            keep[index] = True
            stack += [(a, index), (index, b)]
    return [p for p, k in zip(points, keep) if k]


def Area(ring):
    # знаковая площадь на плоскости lon/lat: > 0 — обход против часовой стрелки
    return sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1])) / 2


def Polygons(geometry):
    return geometry['coordinates'] if geometry['type'] == 'MultiPolygon' else [geometry['coordinates']]


def Clean(geometry):
    polygons = []
    for polygon in Polygons(geometry):
        rings = [[[round(x, DIGITS), round(y, DIGITS)] for x, y, *_ in Simplify(ring)] for ring in polygon]
        if len(rings[0]) < 4:  # мелкие острова пропадают вместе с их дырами
            continue
        rings = [r for r in rings if len(r) >= 4]
        # внешний контур — по часовой стрелке, дыры — против (порядок d3)
        rings = [r[::-1] if (Area(r) > 0) == (i == 0) else r for i, r in enumerate(rings)]
        polygons.append(rings)
    return {'type': 'MultiPolygon', 'coordinates': polygons}


def Main():
    russia = requests.get(RUSSIA, timeout=60).json()['features']
    url = requests.get(UKRAINE_API, timeout=60).json()['simplifiedGeometryGeoJSON']
    ukraine = requests.get(url, timeout=120).json()['features']
    crimea = [f for f in ukraine if f['properties']['shapeName'] in ('Autonomous Republic of Crimea', 'Sevastopol')]
    features = []
    for f, name in [(f, f['properties']['name']) for f in russia] + \
                   [(f, f['properties']['shapeName']) for f in crimea]:
        region = DbName(name)
        features.append({'type': 'Feature', 'id': region, 'properties': {'region': region},
                         'geometry': Clean(f['geometry'])})
    ids = [f['id'] for f in features]
    assert len(ids) == len(set(ids)) == 85, (len(ids), len(set(ids)))
    missing = sorted(set(DB_REGIONS) - set(ids))
    OUT.write_text(json.dumps({'type': 'FeatureCollection', 'features': features}, ensure_ascii=False,
                              separators=(',', ':')))
    print(f'{OUT}: {len(features)} регионов, {OUT.stat().st_size / 1024:.0f} КБ; нет на карте: {missing}')


if __name__ == '__main__':
    Main()

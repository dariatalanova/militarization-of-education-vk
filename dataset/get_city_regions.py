"""Регион и район по городу ВК (city_id) через VK API database.getCities — для пабликов, которым build_final_events.py
не нашёл регион ни по справочнику, ни по ИНН, ни по соседним пабликам того же города (обычно сёла и посёлки).

У database.getCities нет поиска по id: ищем по названию (q) и берём город с тем же id; сначала в России, потом в
Украине (оккупированные территории в ВК часто записаны там). Названия регионов ВК приводятся к названиям из
reference_publics (REGION_FIX), регион вне этого списка остаётся пустым.

    python dataset/get_city_regions.py --cities cities.txt --regions regions.txt   # cities.txt: строки «city_id|название»
    python dataset/get_city_regions.py --cities cities.txt --regions regions.txt --remap   # только привести названия
    → data/vk/city_regions.csv: city_id, city_name, vk_title, vk_area, vk_region, vk_country, region
"""
import argparse
import os
import re
import time

import pandas as pd
import requests
from dotenv import dotenv_values

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT = os.path.join(ROOT, 'data', 'vk', 'city_regions.csv')
COUNTRIES = [1, 2]   # Россия, Украина

# названия ВК -> названия справочника (то, что не совпадает после NormalizeRegion)
REGION_FIX = {
    'Москва': 'город Москва', 'Санкт-Петербург': 'город Санкт-Петербург', 'Севастополь': 'город Севастополь',
    'Крым': 'Республика Крым', 'Автономная Республика Крым': 'Республика Крым',
    'Донецкая область': 'Донецкая Народная Республика', 'Луганская область': 'Луганская Народная Республика',
    'Чувашская Республика - Чувашия': 'Чувашская Республика',
    # у некоторых городов ВК вместо региона пишет сам город
    'Евпатория': 'Республика Крым', 'Ялта': 'Республика Крым', 'Новороссийск': 'Краснодарский край',
    'Миасс': 'Челябинская область', 'Саранск': 'Республика Мордовия',
}


def Region(vk_region, known):
    # длинное тире ВК -> дефис справочника; регион вне справочника -> пусто
    if not isinstance(vk_region, str):
        return None
    name = vk_region.replace(' — ', ' - ')
    name = REGION_FIX.get(name, name)
    return name if name in known else None


def Tokens():
    env = dotenv_values(os.path.join(ROOT, '.env'))
    return [v for k, v in sorted(env.items()) if k.startswith('TOKEN_') and v]


def Call(token, **params):
    r = requests.get('https://api.vk.com/method/database.getCities', timeout=20,
                     params={**params, 'access_token': token, 'v': '5.199', 'lang': 'ru'}).json()
    if 'error' in r:
        raise RuntimeError(r['error'].get('error_msg'))
    return r['response']['items']


def Lookup(tokens, city_id, name):
    queries = dict.fromkeys([name, re.sub(r'\s*\(.*\)\s*', '', name).strip()])
    for country in COUNTRIES:
        for q in queries:
            if not q:
                continue
            items = Call(tokens[0], country_id=country, q=q, need_all=1, count=1000)
            tokens.append(tokens.pop(0))   # по кругу, чтобы не упереться в лимит 3 запроса/с
            time.sleep(0.2)
            for item in items:
                if item['id'] == city_id:
                    return item['title'], item.get('area'), item.get('region'), country
    return None, None, None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cities', required=True, help='файл со строками «city_id|название»')
    parser.add_argument('--regions', required=True, help='файл со списком названий регионов справочника, по строке')
    parser.add_argument('--out', default=OUT, help='куда записать (по умолчанию data/vk/city_regions.csv)')
    parser.add_argument('--remap', action='store_true', help='без запросов к ВК: заново привести регионы в готовом файле')
    args = parser.parse_args()
    known = {r.strip() for r in open(args.regions) if r.strip()}
    if args.remap:
        out = pd.read_csv(args.out)
        out['region'] = out.vk_region.map(lambda r: Region(r, known))
        Save(out, args.out)
        return

    # рабочие токены: у части приложений ВК доступ заблокирован
    tokens = []
    for t in Tokens():
        try:
            Call(t, country_id=1, q='Москва', count=1)
            tokens.append(t)
        except RuntimeError:
            pass
    print(f'токенов: {len(tokens)}')

    rows = []
    for line in open(args.cities):
        city_id, name = line.rstrip('\n').split('|')[:2]
        title, area, region, country = Lookup(tokens, int(city_id), name)
        rows.append({'city_id': int(city_id), 'city_name': name, 'vk_title': title, 'vk_area': area,
                     'vk_region': region, 'vk_country': country, 'region': Region(region, known)})
        if len(rows) % 100 == 0:
            print(len(rows), flush=True)
    Save(pd.DataFrame(rows), args.out)


def Save(out, path):
    out.to_csv(path, index=False)
    print(f'{path}: {len(out)} городов, найдено в ВК {out.vk_title.notna().sum()}, '
          f'регион справочника {out.region.notna().sum()}')
    unknown = out[out.vk_region.notna() & out.region.isna()].vk_region.value_counts()
    if len(unknown):
        print('регионы ВК не из справочника:\n' + unknown.to_string())


if __name__ == '__main__':
    main()

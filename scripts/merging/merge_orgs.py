import os
import sys
import time
import pandas as pd
from dotenv import load_dotenv

# функции сбора и разбора сайтов из ВК
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scraping-vk'))
load_dotenv('../../.env')
import get_sites  # noqa: E402

SITES_FILE = '../../data/vk/groups_sites.csv'
ORGS_FILE = '../../data/orgs/groups_orgs_merged.xlsx'
OUTPUT_FILE = '../../data/orgs/orgs_sites.csv'

SITE_COLUMNS = ['site', 'site_host', 'site_type', 'region_code']


def LoadOrgs():
    orgs = pd.read_excel(ORGS_FILE)
    # ИНН читается как float — возвращаем строку без «.0» и с потерянным ведущим нулём (ИНН юрлица — 10 цифр)
    orgs['inn'] = orgs['inn'].astype('Int64').astype('string').str.zfill(10)
    for col in ('unique_id', 'city_id'):
        orgs[col] = orgs[col].astype('Int64')
    return orgs


def FetchSites(ids):
    """Поле site из ВК для пабликов, которых нет в groups_sites.csv"""
    tokens = get_sites.CheckTokens()
    if not tokens:
        get_sites.log.error("Нет рабочих токенов")
        return pd.DataFrame(columns=['id'] + SITE_COLUMNS)

    rows = []
    for i in range(0, len(ids), get_sites.BATCH_SIZE):
        tokens.append(tokens.pop(0))
        groups = get_sites.FetchBatch(tokens, ",".join(map(str, ids[i:i + get_sites.BATCH_SIZE])))
        for group in groups or []:
            site = (group.get('site') or '').strip()
            site_type, host, region = get_sites.ClassifySite(site)
            rows.append({'id': group['id'], 'site': site or None, 'site_host': host,
                         'site_type': site_type, 'region_code': region})
        time.sleep(get_sites.THROTTLE)
    return pd.DataFrame(rows, columns=['id'] + SITE_COLUMNS)


def MergeOrgs():
    orgs = LoadOrgs()
    mine = pd.read_csv(SITES_FILE, low_memory=False, usecols=['owner_id'] + SITE_COLUMNS)
    mine['id'] = mine['owner_id'].abs()
    mine = mine.drop(columns='owner_id').assign(site_source='mine')

    missing = sorted(set(orgs['id']) - set(mine['id']))
    print(f"Пабликов в файле с ИНН: {orgs['id'].nunique()}, есть в groups_sites: "
          f"{orgs['id'].nunique() - len(missing)}, запрашиваем в ВК: {len(missing)}")
    fetched = FetchSites(missing).assign(site_source='vk_api')

    sites = pd.concat([mine, fetched], ignore_index=True)
    res = orgs.merge(sites, on='id', how='left')
    res['region_code'] = res['region_code'].astype('Int64')
    res.to_csv(OUTPUT_FILE, index=False)

    print(f"Сохранено {len(res)} строк в {OUTPUT_FILE}")
    print(res['site_source'].value_counts(dropna=False).to_string())
    print(res['site_type'].value_counts(dropna=False).to_string())


if __name__ == '__main__':
    MergeOrgs()

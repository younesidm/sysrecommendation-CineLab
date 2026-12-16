"""Builds a test catalogue from MovieLens only (no Wikidata) so the algorithms can be smoke-tested offline.

python -m tests.fake_catalog data/raw/ml-latest-small.zip /tmp/fake
"""
import csv
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

zpath, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
z = zipfile.ZipFile(zpath)
read = lambda name: list(csv.DictReader(io.TextIOWrapper(z.open(f'ml-latest-small/{name}'), encoding='utf-8')))
ratings = read('ratings.csv')
counts = Counter(r['movieId'] for r in ratings)
items = []
for m in read('movies.csv'):
    if counts[m['movieId']] < 10:
        continue
    title = m['title'].rsplit(' (', 1)
    year = int(title[1][:4]) if len(title) == 2 and title[1][:4].isdigit() else None
    genres = [g for g in m['genres'].split('|') if g != '(no genres listed)']
    items.append({'id': f"m{m['movieId']}", 'kind': 'film', 'ml_id': int(m['movieId']), 'imdb': None, 'qid': None,
                  'title': title[0], 'title_en': title[0], 'year': year, 'end_year': None, 'genres': genres, 'keywords': [],
                  'directors': [], 'cast': [], 'countries': [], 'overview_fr': '', 'overview_en': f'A {" ".join(genres).lower()} film.',
                  'poster': None, 'image': None, 'trailer': 'dQw4w9WgXcQ' if len(items) % 3 == 0 else None, 'trailer_lang': None,
                  'duration': 100, 'seasons': None, 'sitelinks': 10, 'wiki_fr': None, 'wiki_en': None})
for k in range(30):
    items.append({**items[k], 'id': f's{k}', 'kind': 'serie', 'ml_id': None, 'title': f'Série {k}', 'seasons': 3, 'sitelinks': 50 + k,
                  'poster': 'x'})
(out / 'catalog.json').write_text(json.dumps(items), encoding='utf-8')
keep = {it['id'] for it in items}
with open(out / 'ratings.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['user', 'item', 'rating', 'ts'])
    for r in ratings:
        if f"m{r['movieId']}" in keep:
            w.writerow([r['userId'], f"m{r['movieId']}", r['rating'], r['timestamp']])
print(len(items), 'items')

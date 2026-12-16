"""Build the catalogue once: MovieLens ratings + Wikidata/Wikipedia metadata.

Run inside the backend container:  python -m app.prep --out /app/data
"""
import argparse
import csv
import hashlib
import http.client
import io
import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

UA = 'CineLab/1.0 (educational recommender-system demo)'
ML_URL = 'https://files.grouplens.org/datasets/movielens/ml-latest-small.zip'
SPARQL = 'https://query.wikidata.org/sparql'
MIN_RATINGS = 10
N_SERIES = 200
TRAILER_WORDS = ('trailer', 'teaser', 'bande-annonce')
SERIES_GENRES = [
    ('animat', 'Animation'), ('anime', 'Animation'), ('sitcom', 'Comedy'), ('comedy', 'Comedy'),
    ('crime', 'Crime'), ('police', 'Crime'), ('detective', 'Crime'), ('drama', 'Drama'), ('soap', 'Drama'),
    ('fantasy', 'Fantasy'), ('science fiction', 'Sci-Fi'), ('horror', 'Horror'), ('thriller', 'Thriller'),
    ('adventure', 'Adventure'), ('action', 'Action'), ('mystery', 'Mystery'), ('romance', 'Romance'),
    ('romantic', 'Romance'), ('documentary', 'Documentary'), ('war', 'War'), ('western', 'Western'),
    ('musical', 'Musical'), ('children', 'Children'), ('teen', 'Children'), ('family', 'Children'),
    ('superhero', 'Action'), ('supernatural', 'Fantasy'), ('dystopia', 'Sci-Fi'), ('legal', 'Drama'),
    ('medical', 'Drama'), ('political', 'Drama'), ('historical', 'Drama'), ('black comedy', 'Comedy'),
]


def fetch(url, data=None, accept='application/json', tries=6):
    headers = {'User-Agent': UA, 'Accept': accept}
    if data is not None:
        data = urllib.parse.urlencode(data).encode()
        headers['Content-Type'] = 'application/x-www-form-urlencoded'
    delay = 2.0
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=90) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
            try:
                wait = min(float(e.headers.get('Retry-After') or delay), 120.0)
            except ValueError:  # Retry-After may be an HTTP date
                wait = delay
            print(f'  HTTP {e.code}', flush=True)
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError):
            if attempt == tries - 1:
                raise
            wait = delay
        print(f'  retry in {wait:.0f}s', flush=True)
        time.sleep(wait)
        delay = min(delay * 2, 120.0)


CACHE = None


def sparql(query):
    """Cached per query on disk; a truncated (timed-out) response is retried."""
    key = CACHE / (hashlib.sha1(query.encode()).hexdigest() + '.json') if CACHE else None
    if key and key.exists():
        return json.loads(key.read_text(encoding='utf-8'))
    for attempt in range(4):
        try:
            rows = json.loads(fetch(SPARQL, {'query': query}, 'application/sparql-results+json'))['results']['bindings']
            break
        except json.JSONDecodeError:
            if attempt == 3:
                raise
            print('  truncated response, retrying', flush=True)
            time.sleep(10 * (attempt + 1))
    time.sleep(1.0)
    rows = [{k: v['value'] for k, v in row.items()} for row in rows]
    if key:
        key.write_text(json.dumps(rows), encoding='utf-8')
    return rows


def qid(uri):
    return uri.rsplit('/', 1)[-1]


def chunks(values, size):
    for start in range(0, len(values), size):
        yield values[start:start + size]


def load_movielens(raw):
    zip_path = raw / 'ml-latest-small.zip'
    if not zip_path.exists():
        print('Downloading MovieLens…', flush=True)
        zip_path.write_bytes(fetch(ML_URL, accept='*/*'))
    z = zipfile.ZipFile(zip_path)

    def table(name):
        return list(csv.DictReader(io.TextIOWrapper(z.open(f'ml-latest-small/{name}'), encoding='utf-8')))
    return table('movies.csv'), table('ratings.csv'), table('links.csv'), table('tags.csv')


def split_title(raw_title):
    m = re.match(r'^(.*?)\s*\((\d{4})(?:[–-]\d{0,4})?\)\s*$', raw_title.strip())
    title, year = (m.group(1), int(m.group(2))) if m else (raw_title.strip(), None)
    m = re.match(r'^(.*), (The|A|An|Les|Le|La|L\'|Il|El|Die|Das|Der)$', title)
    if m:
        title = f"{m.group(2)} {m.group(1)}".replace("L' ", "L'")
    return title, year


def base_query(values, extra=''):
    return f'''SELECT ?imdb ?item ?fr ?en ?frTitle ?enTitle ?duration ?seasons ?start ?end ?image ?sl WHERE {{
  VALUES ?imdb {{ {values} }}
  ?item wdt:P345 ?imdb ; wikibase:sitelinks ?sl .
  OPTIONAL {{ ?item rdfs:label ?fr FILTER(LANG(?fr) = "fr") }}
  OPTIONAL {{ ?item rdfs:label ?en FILTER(LANG(?en) = "en") }}
  OPTIONAL {{ ?fa schema:about ?item ; schema:isPartOf <https://fr.wikipedia.org/> ; schema:name ?frTitle }}
  OPTIONAL {{ ?ea schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> ; schema:name ?enTitle }}
  OPTIONAL {{ ?item wdt:P2047 ?duration }}
  OPTIONAL {{ ?item wdt:P2437 ?seasons }}
  OPTIONAL {{ ?item wdt:P580 ?start }}
  OPTIONAL {{ ?item wdt:P582 ?end }}
  OPTIONAL {{ ?item wdt:P18 ?image }}
}}'''


def wikidata_details(imdb_ids):
    info, trailers, people = {}, defaultdict(list), defaultdict(list)
    for n, batch in enumerate(chunks(imdb_ids, 120), 1):
        print(f'  Wikidata batch {n}/{(len(imdb_ids) + 119) // 120}', flush=True)
        values = ' '.join(f'"{i}"' for i in batch)
        for row in sparql(base_query(values)):
            current = info.get(row['imdb'])
            if current is None or (row.get('enTitle') and not current.get('enTitle')) or int(row['sl']) > int(current['sl']):
                info[row['imdb']] = row
        for row in sparql(f'''SELECT ?imdb ?yt ?roleLabel ?lang WHERE {{
  VALUES ?imdb {{ {values} }}
  ?item wdt:P345 ?imdb ; p:P1651 ?st . ?st ps:P1651 ?yt .
  FILTER NOT EXISTS {{ ?st wikibase:rank wikibase:DeprecatedRank }}
  OPTIONAL {{ ?st pq:P3831 ?role . ?role rdfs:label ?roleLabel FILTER(LANG(?roleLabel) = "en") }}
  OPTIONAL {{ ?st pq:P407 ?lang }}
}}'''):
            trailers[row['imdb']].append(row)
        for small in chunks(batch, 30):
            small_values = ' '.join(f'"{i}"' for i in small)
            for row in sparql(f'''SELECT ?imdb ?p ?v ?fr ?en ?sl WHERE {{
  VALUES ?imdb {{ {small_values} }}
  VALUES ?p {{ wdt:P57 wdt:P161 wdt:P136 wdt:P170 wdt:P495 }}
  ?item wdt:P345 ?imdb ; ?p ?v .
  ?v wikibase:sitelinks ?sl .
  OPTIONAL {{ ?v rdfs:label ?fr FILTER(LANG(?fr) = "fr") }}
  OPTIONAL {{ ?v rdfs:label ?en FILTER(LANG(?en) = "en") }}
}}'''):
                people[row['imdb']].append(row)
    return info, trailers, people


def pick_trailer(rows, year):
    """Prefer statements explicitly marked as trailer/teaser; never a full-length video."""
    scored = []
    for row in rows:
        role = (row.get('roleLabel') or '').lower()
        if role and not any(w in role for w in TRAILER_WORDS):
            continue
        if not role and (year or 0) < 1975:
            continue  # old public-domain films often link the full film, not a teaser
        lang = qid(row.get('lang', ''))
        rank = (0 if role else 1, {'Q150': 0, 'Q1860': 1}.get(lang, 2))
        scored.append((rank, row['yt'], {'Q150': 'fr', 'Q1860': 'en'}.get(lang)))
    scored.sort()
    return list(dict.fromkeys((yt, lang) for _, yt, lang in scored))


FULL_LENGTH = ('full movie', 'full film', 'film complet', 'película completa', 'full episode')
YT_CACHE = {}


def youtube_title(video_id):
    """Public oEmbed check (no key). Returns the video title, or '' if deleted, private, non-embeddable or full-length."""
    if not isinstance(YT_CACHE.get(video_id), str):
        url = 'https://www.youtube.com/oembed?format=json&url=' + urllib.parse.quote(f'https://www.youtube.com/watch?v={video_id}')
        try:
            title = json.loads(fetch(url)).get('title', '')
            YT_CACHE[video_id] = '' if any(w in title.lower() for w in FULL_LENGTH) else title
        except urllib.error.HTTPError as e:
            if e.code not in (400, 401, 403, 404):
                raise
            YT_CACHE[video_id] = ''
        time.sleep(0.15)
    return YT_CACHE[video_id]


STOP = {'the', 'and', 'les', 'des', 'une', 'for', 'with', 'from', 'official', 'trailer', 'teaser', 'bande', 'annonce', 'film', 'movie'}


def words(text):
    text = unicodedata.normalize('NFKD', text or '').encode('ascii', 'ignore').decode().lower()
    return {w for w in re.findall(r'[a-z0-9]+', text) if (len(w) >= 3 or w.isdigit()) and w not in STOP}


def title_match(names, video_title):
    """Number of significant words shared by the film's titles and the video title (0 = probably another film)."""
    film = set().union(*(words(n) for n in names if n))
    if not film:  # very short titles ("Up", "It"): require the exact name
        return int(any(n and re.search(rf'\b{re.escape(n.lower())}\b', video_title.lower()) for n in names))
    return len(film & words(video_title))


def choose_trailer(candidates, names):
    for video_id, lang in candidates:
        title = youtube_title(video_id)
        if title and title_match(names, title) > 0:
            return video_id, lang
    return None, None


def wikipedia(lang, titles, images):
    """Intro extracts (+ poster thumbnails for English) by batches of 20 titles."""
    out = {}
    titles = sorted(set(t for t in titles if t))
    for n, batch in enumerate(chunks(titles, 20), 1):
        if n % 10 == 1:
            print(f'  {lang}.wikipedia batch {n}/{(len(titles) + 19) // 20}', flush=True)
        params = {'action': 'query', 'format': 'json', 'formatversion': '2', 'redirects': '1', 'titles': '|'.join(batch),
                  'prop': 'extracts|pageimages' if images else 'extracts', 'exintro': '1', 'explaintext': '1', 'exlimit': '20'}
        if images:
            params.update({'piprop': 'thumbnail', 'pithumbsize': '500', 'pilicense': 'any'})
        url = f'https://{lang}.wikipedia.org/w/api.php?' + urllib.parse.urlencode(params)
        key = CACHE / ('wp-' + hashlib.sha1(url.encode()).hexdigest() + '.json') if CACHE else None
        if key and key.exists():
            data = json.loads(key.read_text(encoding='utf-8'))
        else:
            data = json.loads(fetch(url))
            if key:
                key.write_text(json.dumps(data), encoding='utf-8')
            time.sleep(0.3)
        q = data.get('query', {})
        back = {t: t for t in batch}
        for step in q.get('normalized', []) + q.get('redirects', []):
            for original, target in list(back.items()):
                if target == step['from']:
                    back[original] = step['to']
        pages = {p['title']: p for p in q.get('pages', []) if not p.get('missing')}
        for original, final in back.items():
            page = pages.get(final)
            if page:
                out[original] = {'extract': clean_extract(page.get('extract', '')),
                                 'thumb': (page.get('thumbnail') or {}).get('source')}
    return out


def clean_extract(text, limit=700):
    text = re.sub(r'\s+', ' ', re.sub(r'\([^()]*\)', '', text or '')).replace(' ,', ',').strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind('. '), cut.rfind('! '), cut.rfind('? '))
    return cut[:end + 1] if end > 200 else cut.rsplit(' ', 1)[0] + '…'


def year_of(value):
    return int(value[:4]) if value and value[:4].isdigit() else None


def label(row):
    return row.get('fr') or row.get('en')


def series_candidates():
    rows = sparql('''SELECT ?item ?imdb ?sl WHERE {
  VALUES ?type { wd:Q5398426 wd:Q581714 wd:Q1259759 }
  ?item wdt:P31 ?type ; wdt:P345 ?imdb ; wikibase:sitelinks ?sl .
  FILTER(?sl >= 40 && STRSTARTS(?imdb, "tt"))
} ORDER BY DESC(?sl) LIMIT 600''')
    seen, out = set(), []
    for row in rows:
        if row['item'] not in seen:
            seen.add(row['item'])
            out.append(row['imdb'])
    return out


def build(out, raw):
    yt_file = Path(raw) / 'youtube-check.json'
    if yt_file.exists():
        YT_CACHE.update(json.loads(yt_file.read_text(encoding='utf-8')))
    try:
        _build(out, raw)
    finally:
        yt_file.write_text(json.dumps(YT_CACHE), encoding='utf-8')


def _build(out, raw):
    movies, ratings, links, tags = load_movielens(raw)
    counts = Counter(r['movieId'] for r in ratings)
    keep = {m['movieId'] for m in movies if counts[m['movieId']] >= MIN_RATINGS}
    imdb_of = {l['movieId']: 'tt' + l['imdbId'] for l in links if l['movieId'] in keep}
    tag_words = defaultdict(Counter)
    for t in tags:
        if t['movieId'] in keep:
            tag_words[t['movieId']][t['tag'].strip().lower()] += 1
    print(f'{len(keep)} films with >= {MIN_RATINGS} ratings', flush=True)

    print('Selecting popular series…', flush=True)
    series_ids = series_candidates()
    all_ids = sorted(set(imdb_of.values())) + [i for i in series_ids if i not in set(imdb_of.values())]
    print('Wikidata details…', flush=True)
    info, trailers, people = wikidata_details(all_ids)

    items = []
    for m in movies:
        if m['movieId'] not in keep:
            continue
        imdb = imdb_of.get(m['movieId'])
        wd = info.get(imdb, {})
        en_title, year = split_title(m['title'])
        items.append({'id': f"m{m['movieId']}", 'kind': 'film', 'ml_id': int(m['movieId']), 'imdb': imdb, 'wd': wd,
                      'title_en': en_title, 'year': year,
                      'genres': [g for g in m['genres'].split('|') if g not in ('(no genres listed)', 'IMAX')],
                      'keywords': [w for w, _ in tag_words[m['movieId']].most_common(12)]})
    for imdb in series_ids:
        wd = info.get(imdb)
        if not wd or not wd.get('enTitle') or len([i for i in items if i['kind'] == 'serie']) >= N_SERIES:
            continue
        items.append({'id': f"s{qid(wd['item'])}", 'kind': 'serie', 'ml_id': None, 'imdb': imdb, 'wd': wd,
                      'title_en': wd.get('en') or wd['enTitle'], 'year': year_of(wd.get('start')), 'genres': [], 'keywords': []})

    print('Wikipedia summaries and posters…', flush=True)
    en = wikipedia('en', [i['wd'].get('enTitle') for i in items], images=True)
    fr = wikipedia('fr', [i['wd'].get('frTitle') for i in items], images=False)
    # English page images skip logos and non-free posters for many series: try the French page image instead
    missing = [i['wd'].get('frTitle') for i in items if not (en.get(i['wd'].get('enTitle')) or {}).get('thumb')]
    fr_images = wikipedia('fr', missing, images=True)

    catalog = []
    for it in items:
        wd, imdb = it.pop('wd'), it['imdb']
        rows = people.get(imdb, [])

        def names(prop, n):
            chosen = sorted((r for r in rows if r['p'].endswith(prop)), key=lambda r: -int(r['sl']))
            return list(dict.fromkeys(label(r) for r in chosen if label(r)))[:n]
        wd_genres = [r.get('en', '') for r in rows if r['p'].endswith('P136') and r.get('en')]
        if it['kind'] == 'serie':
            it['genres'] = sorted({g for wg in wd_genres for key, g in SERIES_GENRES if key in wg.lower()}) or ['Drama']
        en_page, fr_page = en.get(wd.get('enTitle')) or {}, fr.get(wd.get('frTitle')) or {}
        trailer, trailer_lang = choose_trailer(pick_trailer(trailers.get(imdb, []), it['year']), [it['title_en'], wd.get('fr'), wd.get('enTitle')])
        image = wd.get('image')
        commons = lambda width: ('https://commons.wikimedia.org/wiki/Special:FilePath/'
                                 + urllib.parse.quote(image.rsplit('/', 1)[-1]) + f'?width={width}') if image else None
        poster = en_page.get('thumb') or (fr_images.get(wd.get('frTitle')) or {}).get('thumb') or commons(500)
        catalog.append({
            **it, 'qid': qid(wd['item']) if wd.get('item') else None,
            'title': wd.get('fr') or it['title_en'],
            'keywords': list(dict.fromkeys(it['keywords'] + [g.lower() for g in wd_genres]))[:20],
            'directors': names('P57', 3) or names('P170', 3), 'cast': names('P161', 8),
            'countries': names('P495', 3),
            'overview_fr': fr_page.get('extract') or '', 'overview_en': en_page.get('extract') or '',
            'poster': poster,
            'image': commons(1280),
            'trailer': trailer, 'trailer_lang': trailer_lang,
            'duration': round(float(wd['duration'])) if wd.get('duration') else None,
            'seasons': int(float(wd['seasons'])) if wd.get('seasons') else None,
            'end_year': year_of(wd.get('end')),
            'sitelinks': int(wd.get('sl') or 0),
            'wiki_fr': wd.get('frTitle'), 'wiki_en': wd.get('enTitle'),
        })

    # One video claimed by several titles (Wikidata mistakes): keep it only for the best-matching title
    claims = defaultdict(list)
    for c in catalog:
        if c['trailer']:
            claims[c['trailer']].append(c)
    for video_id, owners in claims.items():
        if len(owners) > 1:
            title = YT_CACHE[video_id]
            # tie-break: year in the video title, then the better-known title (mistakes copy famous trailers to namesakes)
            score = lambda c: (title_match([c['title_en'], c['title'], c['wiki_en']], title), str(c['year']) in title, c['sitelinks'])
            best = max(owners, key=score)
            for c in owners:
                if c is not best:
                    c['trailer'] = c['trailer_lang'] = None
            print(f'  shared trailer {video_id} kept for {best["title_en"]} ({best["year"]})', flush=True)

    film_ids = {str(c['ml_id']) for c in catalog if c['kind'] == 'film'}
    with open(out / 'ratings.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['user', 'item', 'rating', 'ts'])
        for r in ratings:
            if r['movieId'] in film_ids:
                w.writerow([r['userId'], f"m{r['movieId']}", r['rating'], r['timestamp']])
    (out / 'catalog.json').write_text(json.dumps(catalog, ensure_ascii=False, indent=0), encoding='utf-8')
    stats = {
        'films': sum(c['kind'] == 'film' for c in catalog), 'series': sum(c['kind'] == 'serie' for c in catalog),
        'with_poster': sum(bool(c['poster']) for c in catalog), 'with_trailer': sum(bool(c['trailer']) for c in catalog),
        'with_overview_fr': sum(bool(c['overview_fr']) for c in catalog),
    }
    print(json.dumps(stats), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='data')
    parser.add_argument('--raw', default='data/raw')
    args = parser.parse_args()
    out, raw = Path(args.out), Path(args.raw)
    out.mkdir(parents=True, exist_ok=True)
    CACHE = raw / 'wikidata-cache'
    CACHE.mkdir(parents=True, exist_ok=True)
    build(out, raw)

import hmac
import os
import re
import secrets
import time
from collections import Counter
from contextlib import asynccontextmanager
from urllib.parse import quote

import numpy as np
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import evaluation
from .algos import content, neighbors
from .algos.baselines import simulate
from .algos.registry import ALGOS, CHAPTERS, REGISTRY
from .core import GENRES_FR, LIKE, top_k
from .db import Store
from .engine import Engine, NotReady

STATE_DIR = os.environ.get('CINELAB_STATE', '/var/lib/cinelab')
THUMBS = {'down': 1.0, 'up': 4.0, 'love': 5.0}
AVATARS = ['green', 'blue', 'amber', 'pink', 'violet', 'teal', 'red', 'slate']
state = {}


def seed_profiles(store, engine):
    """Four MovieLens spectators with contrasted tastes + their real rating history."""
    if store.profiles():
        return
    by_user = {}
    for user, item, rating, _, _ in engine.ml_records:
        by_user.setdefault(user, []).append((item, rating))
    G = engine.catalog.G
    genres = engine.catalog.genres
    global_share = G.sum(0) / G.sum()
    chosen = []
    for name, wanted, tagline in [('Inès', ['Sci-Fi'], 'Science-fiction et grands espaces'),
                                  ('Karim', ['Comedy', 'Romance'], 'Comédies et histoires d’amour'),
                                  ('Léa', ['Animation', 'Children'], 'Animation et films en famille'),
                                  ('Sam', ['Crime', 'Thriller'], 'Polars et thrillers')]:
        cols = [genres.index(g) for g in wanted]
        best, best_lift = None, 0
        for user, rows in by_user.items():
            liked = [i for i, r in rows if r >= LIKE]
            if not 60 <= len(rows) <= 400 or len(liked) < 25 or user in chosen:
                continue
            share = G[liked][:, cols].sum() / max(G[liked].sum(), 1)
            lift = share / global_share[cols].sum()
            if lift > best_lift:
                best, best_lift = user, lift
        if best is None:
            continue
        chosen.append(best)
        store.add_profile(name=name, avatar=AVATARS[len(chosen) - 1], ml_user=int(best.split(':')[1]),
                          genres=wanted, tagline=f'{tagline} · spectateur MovieLens n°{best.split(":")[1]}')


@asynccontextmanager
async def lifespan(app):
    store = Store()
    os.makedirs(STATE_DIR, exist_ok=True)
    engine = Engine(store, STATE_DIR)
    seed_profiles(store, engine)
    last = store.setting('last_evaluation')
    if last:
        engine.evaluation = last
    state.update(store=store, engine=engine)
    yield


app = FastAPI(title='CinéLab', lifespan=lifespan)


@app.exception_handler(NotReady)
async def not_ready(request, exc):
    return JSONResponse({'detail': str(exc)}, status_code=503)


def S():
    return state['store']


def E():
    return state['engine']


def clean(value, depth=0):
    """JSON-safe copy of algorithm info (drops large arrays, nan → None)."""
    if isinstance(value, dict):
        return {k: clean(v, depth + 1) for k, v in value.items() if not k.startswith('_') and k not in ('profile', 'contrib')}
    if isinstance(value, (list, tuple)):
        return [clean(v, depth + 1) for v in value[:50]]
    if isinstance(value, np.ndarray):
        return None if value.size > 50 else clean(value.tolist(), depth)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else round(float(value), 4)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def get_profile(pid):
    p = S().profile(pid)
    if not p:
        raise HTTPException(404, 'Profil introuvable')
    return p


def allowed_mask(kind):
    cat = E().catalog
    if kind == 'film':
        return cat.is_film.copy()
    if kind == 'serie':
        return ~cat.is_film
    return None


def profile_ctx(p, kind=None):
    return E().ctx(p.key, declared=p.genres, allowed=allowed_mask(kind))


def items_out(ctx, algo_id, out, k, p=None, explain=0):
    eng = E()
    algo = REGISTRY.get(algo_id)
    rows = []
    for rank, (i, score) in enumerate(top_k(out, ctx, k)):
        reason = None
        if explain and rank < explain and algo is not None and algo.explain is not None:
            try:
                reason = algo.explain(ctx, eng.full, i, out, p or {})
            except NotReady:
                reason = None
        rows.append(eng.catalog.public(i, score, reason))
    return rows


def run_row(p, algo_id, k=20, kind=None, overrides=None, explain=8):
    ctx = profile_ctx(p, kind)
    t0 = time.time()
    algo, params, out = E().run(algo_id, ctx, overrides)
    items = items_out(ctx, algo_id, out, k, params, explain)
    return {'algo': algo_id, 'algo_name': algo.name, 'chapter': algo.chapter, 'items': items,
            'info': clean(out.info), 'params': params, 'ms': round(1000 * (time.time() - t0), 1)}


# ---------------- profiles ----------------

class NewProfile(BaseModel):
    name: str = Field(min_length=1, max_length=30)
    avatar: str = 'green'
    genres: list[str] = Field(default_factory=list, max_length=8)


def profile_json(p):
    hist = E().live.get(p.key, [])
    return {'id': p.id, 'name': p.name, 'avatar': p.avatar, 'key': p.key, 'genres': p.genres,
            'genres_fr': [GENRES_FR.get(g, g) for g in p.genres], 'tagline': p.tagline,
            'movielens': p.ml_user is not None, 'history': len({r[1] for r in hist})}


@app.get('/profiles')
def profiles():
    return [profile_json(p) for p in S().profiles()]


@app.post('/profiles')
def create_profile(data: NewProfile):
    genres = [g for g in data.genres if g in E().catalog.genres]
    avatar = data.avatar if data.avatar in AVATARS else 'green'
    p = S().add_profile(name=data.name.strip(), avatar=avatar, genres=genres,
                        tagline='Nouveau profil : démarrage à froid')
    return profile_json(p)


@app.patch('/profiles/{pid}')
def update_profile(pid: int, data: NewProfile):
    get_profile(pid)
    genres = [g for g in data.genres if g in E().catalog.genres]
    return profile_json(S().update_profile(pid, name=data.name.strip(), genres=genres,
                                           avatar=data.avatar if data.avatar in AVATARS else 'green'))


@app.delete('/profiles/{pid}', status_code=204)
def delete_profile(pid: int):
    p = get_profile(pid)
    if p.ml_user is not None:
        raise HTTPException(400, 'Les profils MovieLens de démonstration sont conservés.')
    S().delete_profile(pid)
    E().live.pop(p.key, None)


@app.get('/genres')
def genres():
    cat = E().catalog
    counts = Counter(g for it in cat.items for g in it['genres'])
    return [{'id': g, 'label': GENRES_FR.get(g, g), 'count': counts[g]} for g in cat.genres]


# ---------------- home / browse ----------------

def bandit_row(p, k=10):
    eng = E()
    policy = S().setting('bandit_policy', {'policy': 'thompson', 'epsilon': 0.1})
    slate, values = eng.bandit.select(policy['policy'], k, eng.rng, epsilon=policy.get('epsilon', 0.1))
    ids = [eng.catalog.ids[i] for i in slate]
    S().event(p.key, None, 'bandit_impression', {'policy': policy['policy'], 'items': ids})
    eng.bandit.round(policy['policy'])
    for i in slate:
        eng.bandit.update(policy['policy'], i, 0.0)
    algo = REGISTRY[policy['policy']]
    return {'id': 'bandit', 'title': 'À découvrir : séries', 'algo': algo.id, 'algo_name': algo.name, 'chapter': 2,
            'policy': policy['policy'], 'items': [eng.catalog.public(i, v) for i, v in zip(slate, values)]}


def safe_row(p, row_id, title, algo_id, **kw):
    if not E().enabled(algo_id):
        return None
    try:
        row = run_row(p, algo_id, **kw)
    except NotReady:
        return None
    if not row['items']:
        return None
    return {'id': row_id, 'title': title, **row}


# Home page rows. Administrators can reorder them, rename them, switch them off and, for 'algo' and 'genres'
# rows, choose the algorithm. 'auto' = learning-to-rank pipeline once trained, adaptive hybrid before.
HOME_ROWS = [
    {'id': 'for_you', 'title': 'Recommandé pour vous', 'type': 'algo', 'algo': 'auto'},
    {'id': 'editorial', 'title': 'La sélection de la rédaction', 'type': 'editorial', 'algo': None},
    {'id': 'top10', 'title': 'Top 10 sur CinéLab cette semaine', 'type': 'algo', 'algo': 'decay', 'k': 10, 'explain': 0},
    {'id': 'because', 'title': 'Parce que vous avez aimé « {title} »', 'type': 'because', 'algo': 'cooc_cosine'},
    {'id': 'neighbours', 'title': 'Les spectateurs comme vous ont aimé', 'type': 'algo', 'algo': 'user_knn'},
    {'id': 'bandit', 'title': 'À découvrir : séries', 'type': 'bandit', 'algo': None},
    {'id': 'sequence', 'title': 'Dans la continuité de vos derniers titres', 'type': 'algo', 'algo': 'sasrec', 'explain': 0},
    {'id': 'series', 'title': 'Séries pour vous', 'type': 'algo', 'algo': 'embeddings', 'only': 'serie'},
    {'id': 'best', 'title': 'Les mieux notés', 'type': 'algo', 'algo': 'bayes_mean', 'explain': 0},
    {'id': 'latent', 'title': 'Vous pourriez aussi aimer', 'type': 'algo', 'algo': 'mf_sgd'},
    {'id': 'discover', 'title': 'Hors des sentiers battus', 'type': 'algo', 'algo': 'content_mmr', 'explain': 0},
    {'id': 'genres', 'title': '{genre} : notre sélection', 'type': 'genres', 'algo': 'hybrid_weighted'},
    {'id': 'popular', 'title': 'Populaires sur CinéLab', 'type': 'algo', 'algo': 'popularity', 'explain': 0},
]
ROW_TYPES = {
    'algo': 'Algorithme au choix', 'genres': 'Deux rangées « genre » (algorithme au choix)',
    'because': 'Titres vus avec votre dernier coup de cœur (co-occurrences, ch.04)',
    'bandit': 'Bandit multi-bras (politique réglée dans l’onglet Bandits)', 'editorial': 'Titres choisis à la main dans Contenu',
}


def home_rows():
    """Default rows merged with the administrator's configuration (its order first)."""
    saved = {r['id']: r for r in S().setting('home_rows', [])}
    order = [r['id'] for r in S().setting('home_rows', []) if any(d['id'] == r['id'] for d in HOME_ROWS)]
    order += [d['id'] for d in HOME_ROWS if d['id'] not in order]
    defaults = {d['id']: d for d in HOME_ROWS}
    rows = []
    for rid in order:
        d, s = defaults[rid], saved.get(rid, {})
        algo = s.get('algo') if d['type'] in ('algo', 'genres') and s.get('algo') else d['algo']
        rows.append({**d, 'title': s.get('title') or d['title'], 'algo': algo, 'enabled': s.get('enabled', True),
                     'default_title': d['title'], 'default_algo': d['algo']})
    return rows


def main_algo():
    eng = E()
    for a in (['hybrid_pipeline'] if 'rankers' in eng.serving.models else []) + ['hybrid_adaptive', 'hybrid_weighted', 'popularity']:
        if eng.enabled(a):
            return a
    return None


def featured_items(kind=None):
    cat = E().catalog
    out = []
    for item_id in S().setting('featured', []):
        i = cat.index.get(item_id)
        if i is not None and not E().hidden[i] and (not kind or cat.items[i]['kind'] == kind):
            out.append(cat.public(i, reason='Choix de la rédaction'))
    return out


def build_row(r, p, ctx, kind, bandit):
    eng = E()
    if r['type'] == 'algo':
        if r.get('only') and kind and kind != r['only']:
            return []
        algo = main_algo() if r['algo'] == 'auto' else r['algo']
        if not algo:
            return []
        row = safe_row(p, r['id'], r['title'], algo, k=r.get('k', 20), kind=r.get('only') or kind, explain=r.get('explain', 8))
        return [row] if row else []
    if r['type'] == 'editorial':
        items = featured_items(kind)
        return [{'id': 'editorial', 'title': r['title'], 'algo': None, 'algo_name': 'Sélection manuelle', 'items': items}] if items else []
    if r['type'] == 'because':
        liked = ctx.items[ctx.pos_mask & ~np.isnan(ctx.ratings)]
        if not len(liked) or not eng.enabled('cooc_cosine'):
            return []
        seed = int(liked[-1])
        sims = neighbors.similar_by_cooc(eng.full, seed, 40)
        if kind:
            sims = [(i, s) for i, s in sims if eng.catalog.items[i]['kind'] == kind]
        items = [eng.catalog.public(i, s) for i, s in sims if not ctx.exclude[i]][:20]
        title = r['title'].replace('{title}', eng.catalog.items[seed]['title'])
        return [{'id': 'because', 'title': title, 'algo': 'cooc_cosine', 'algo_name': REGISTRY['cooc_cosine'].name,
                 'chapter': 4, 'items': items}] if items else []
    if r['type'] == 'bandit':
        policy = S().setting('bandit_policy', {'policy': 'thompson'})['policy']
        if kind == 'film' or not bandit or not eng.enabled(policy):
            return []
        row = bandit_row(p)
        row['title'] = r['title']
        row['items'] = [it for it in row['items'] if not eng.hidden[eng.catalog.index[it['id']]]]
        return [row]
    if r['type'] == 'genres':
        if not eng.enabled(r['algo']):
            return []
        liked = ctx.items[ctx.pos_mask & ~np.isnan(ctx.ratings)]
        top = list(p.genres)[:2] or [g for g, _ in Counter(g for i in liked for g in eng.catalog.items[i]['genres']).most_common(2)]
        out = []
        for g in top:
            mask = eng.catalog.G[:, eng.catalog.genres.index(g)] > 0
            if kind:
                mask &= allowed_mask(kind)
            gctx = eng.ctx(p.key, p.genres, mask)
            try:
                _, params, res = eng.run(r['algo'], gctx)
            except NotReady:
                continue
            items = items_out(gctx, r['algo'], res, 20, params, 8)
            if items:
                algo = REGISTRY[r['algo']]
                out.append({'id': f'genre-{g}', 'title': r['title'].replace('{genre}', GENRES_FR.get(g, g)), 'algo': algo.id,
                            'algo_name': algo.name, 'chapter': algo.chapter, 'items': items})
        return out
    return []


@app.get('/home')
def home(profile: int, kind: str | None = None, bandit: bool = True):
    """bandit=false: refresh without a new bandit impression (the client keeps the row it already shows)."""
    p = get_profile(profile)
    eng = E()
    ctx = profile_ctx(p, kind)
    rows = []
    for r in home_rows():
        if r['enabled']:
            rows.extend(build_row(r, p, ctx, kind, bandit))
    mine = [eng.catalog.public(eng.catalog.index[i]) for i in S().my_list(p.key)
            if i in eng.catalog.index and not eng.hidden[eng.catalog.index[i]]]
    if kind:
        mine = [m for m in mine if m['kind'] == kind]
    if mine:
        rows.insert(1, {'id': 'my_list', 'title': 'Ma liste', 'algo': None, 'items': mine})
    blocked = S().setting('blocked_trailers', {})
    hero = None
    # Editorial picks are featured first, then the first suitable title of the rows in order
    candidates = [({'title': 'La sélection de la rédaction', 'algo_name': None}, featured_items(kind))] + [(r, r['items']) for r in rows]
    for r, items in candidates:
        for it in items:
            full = eng.catalog.items[eng.catalog.index[it['id']]]
            if (full['trailer'] and full['poster'] and (full['overview_fr'] or full['overview_en'])
                    and full['id'] not in blocked):
                hero = {**title_detail(full['id'], p, light=True), 'row': r['title'], 'algo_name': r.get('algo_name')}
                break
        if hero:
            break
    return {'hero': hero, 'rows': rows, 'status': {'phase': eng.phase, 'ready': eng.status()['ready'], 'total': eng.status()['total']}}


@app.get('/browse')
def browse(profile: int, kind: str | None = None, genre: str | None = None, sort: str = 'bayes_mean'):
    p = get_profile(profile)
    eng = E()
    mask = allowed_mask(kind)
    if genre:
        g = eng.catalog.G[:, eng.catalog.genres.index(genre)] > 0
        mask = g if mask is None else (mask & g)
    ctx = eng.ctx(p.key, p.genres, mask)
    ctx.exclude[:] = eng.hidden  # seen titles are listed too, withdrawn ones never
    algo = sort if sort in REGISTRY and REGISTRY[sort].kind == 'ranking' else 'bayes_mean'
    _, params, out = eng.run(algo, ctx)
    return {'items': items_out(ctx, algo, out, 120), 'algo_name': REGISTRY[algo].name}


def wiki_url(lang, title):
    return f'https://{lang}.wikipedia.org/wiki/' + quote(title.replace(' ', '_')) if title else None


def title_detail(item_id, p=None, light=False):
    eng = E()
    if item_id not in eng.catalog.index:
        raise HTTPException(404, 'Titre introuvable')
    i = eng.catalog.index[item_id]
    it = eng.catalog.items[i]
    ds = eng.full.ds
    out = {**eng.catalog.public(i), **{k: it[k] for k in ('directors', 'cast', 'countries', 'keywords', 'wiki_fr', 'wiki_en', 'trailer_lang')},
           'overview': it['overview_fr'] or it['overview_en'], 'overview_lang': 'fr' if it['overview_fr'] else 'en',
           'wiki_fr': wiki_url('fr', it['wiki_fr']), 'wiki_en': wiki_url('en', it['wiki_en']),
           'ratings': int(ds.item_rating_count[i]),
           'mean': None if not np.isfinite(ds.item_mean[i]) else round(float(ds.item_mean[i]), 2)}
    if p is not None:
        mf = eng.serving.get_or_none('mf_sgd')
        if mf is not None and ds.item_rating_count[i] > 0:
            ctx = eng.ctx(p.key, p.genres)
            pred = float(np.clip(mf.predict(ctx, np.array([i]))[0], 0.5, 5))
            out['match'] = {'percent': int(round(100 * (pred - 0.5) / 4.5)), 'predicted': round(pred, 2)}
        if not light:
            out['my_rating'] = S().ratings_of(p.key).get(item_id)
            out['in_list'] = item_id in S().my_list(p.key)
    if not light:
        kind = it['kind']
        out['similar'] = visible(content.similar_items(eng.full, i, 16, kind))[:12]
        out['also_watched'] = visible(neighbors.similar_by_cooc(eng.full, i, 16))[:12]
    return out


def visible(pairs):
    eng = E()
    return [eng.catalog.public(j, s) for j, s in pairs if not eng.hidden[j]]


@app.get('/titles/{item_id}')
def title(item_id: str, profile: int | None = None):
    p = get_profile(profile) if profile is not None else None
    eng = E()
    if item_id in eng.catalog.index and eng.hidden[eng.catalog.index[item_id]]:
        raise HTTPException(404, 'Ce titre a été retiré du catalogue.')
    if p is not None and item_id in eng.catalog.index:
        S().event(p.key, item_id, 'open')  # logged only: opening a page is not treated as a preference
    return title_detail(item_id, p)


@app.get('/search')
def search(q: str = Query(min_length=1, max_length=100)):
    eng = E()
    return {'items': visible(content.search(eng.full, q)), 'semantic': eng.feats.embedding_kind == 'sentence-transformers'}


# ---------------- interactions ----------------

class RateIn(BaseModel):
    profile: int
    item: str
    value: str | None  # down / up / love / None


class ItemIn(BaseModel):
    profile: int
    item: str
    type: str = 'play'
    policy: str | None = None


@app.post('/rate')
def rate(data: RateIn):
    p = get_profile(data.profile)
    eng = E()
    if data.item not in eng.catalog.index or (data.value is not None and data.value not in THUMBS):
        raise HTTPException(422, 'Évaluation invalide')
    rating = THUMBS.get(data.value) if data.value else None
    ts = S().rate(p.key, data.item, rating)
    if rating is not None:
        eng.record(p.key, eng.catalog.index[data.item], rating, 1.0, ts)
    return {'value': data.value, 'rating': rating}


@app.post('/event')
def event(data: ItemIn):
    p = get_profile(data.profile)
    eng = E()
    if data.item not in eng.catalog.index or data.type not in ('play', 'bandit_click'):
        raise HTTPException(422, 'Événement invalide')
    ts = S().event(p.key, data.item, data.type, {'policy': data.policy} if data.policy else {})
    if data.type == 'bandit_click' and data.policy in eng.bandit.S:
        k = eng.bandit.pos.get(eng.catalog.index[data.item])
        if k is not None and eng.bandit.S[data.policy][k] < eng.bandit.N[data.policy][k]:
            eng.bandit.S[data.policy][k] += 1.0  # at most one reward per impression
    if data.type == 'play':
        eng.record(p.key, eng.catalog.index[data.item], float('nan'), 1.0, ts)
    return {'ok': True}


class TrailerReport(BaseModel):
    item: str
    code: int


@app.get('/trailers')
def trailers():
    return {'items': [{'id': it['id'], 'trailer': it['trailer']} for it in E().catalog.items if it['trailer']]}


@app.post('/trailer-report')
def trailer_report(data: TrailerReport):
    """The viewer's browser could not play this trailer (YouTube error 100/101/150): stop featuring it in the hero."""
    if data.item not in E().catalog.index or data.code not in (0, 2, 5, 100, 101, 150):
        raise HTTPException(422, 'Signalement invalide')
    blocked = S().setting('blocked_trailers', {})
    if data.code == 0:  # played fine after all
        blocked.pop(data.item, None)
    else:
        blocked[data.item] = data.code
    S().set_setting('blocked_trailers', blocked)
    return {'blocked': len(blocked)}


@app.post('/list/toggle')
def toggle_list(data: ItemIn):
    p = get_profile(data.profile)
    eng = E()
    if data.item not in eng.catalog.index:
        raise HTTPException(404, 'Titre introuvable')
    added = S().toggle_list(p.key, data.item)
    if added:
        ts = S().event(p.key, data.item, 'list_add')
        eng.record(p.key, eng.catalog.index[data.item], float('nan'), 1.0, ts)
    return {'in_list': added}


@app.get('/list')
def my_list(profile: int):
    p = get_profile(profile)
    cat = E().catalog
    return {'items': [cat.public(cat.index[i]) for i in S().my_list(p.key) if i in cat.index and not E().hidden[cat.index[i]]]}


@app.get('/history')
def history(profile: int):
    p = get_profile(profile)
    eng = E()
    ctx = eng.ctx(p.key)
    rows = []
    for i, r, c, t in list(zip(ctx.items, ctx.ratings, ctx.counts, ctx.ts))[::-1][:300]:
        rows.append({**eng.catalog.public(int(i)), 'rating': None if np.isnan(r) else float(r), 'events': int(c), 'ts': float(t)})
    return {'items': rows, 'count': int(ctx.n)}


# ---------------- lab ----------------

@app.get('/lab/algorithms')
def lab_algorithms():
    eng = E()
    out = []
    for a in ALGOS:
        d = a.describe()
        if a.model:
            d['model_status'] = clean(eng.serving.status.get(a.model, {'state': 'en attente'}))
        d['enabled'] = eng.enabled(a.id)
        d['params'] = {k: {**spec, 'default': v} for (k, spec), v in zip(a.params.items(), admin_defaults(a).values())}
        out.append(d)
    return {'chapters': [{'id': k, 'title': v} for k, v in CHAPTERS.items()], 'algorithms': out}


def admin_defaults(algo):
    """Parameter values used by the platform: the administrator's choice, else the registry default."""
    try:
        return algo.defaults(E().algo_config.get(algo.id, {}).get('params', {}))
    except ValueError:
        return algo.defaults()


class RunIn(BaseModel):
    profile: int
    params: dict = Field(default_factory=dict)
    k: int = Field(default=20, ge=1, le=50)
    kind: str | None = None


@app.post('/lab/run/{algo_id}')
def lab_run(algo_id: str, data: RunIn, authorization: str | None = Header(None)):
    if algo_id not in REGISTRY:
        raise HTTPException(404, 'Algorithme inconnu')
    if REGISTRY[algo_id].kind == 'bandit':
        raise HTTPException(400, 'Les bandits se testent dans l’onglet Bandits.')
    if not E().enabled(algo_id) and not is_admin(authorization):
        raise HTTPException(403, 'Cet algorithme a été désactivé par l’administration.')
    p = get_profile(data.profile)
    try:
        return run_row(p, algo_id, data.k, data.kind, data.params, explain=data.k)
    except ValueError as error:
        raise HTTPException(422, str(error))


@app.get('/lab/status')
def lab_status():
    return clean(E().status())


@app.get('/lab/dataset')
def lab_dataset():
    eng = E()
    ds = eng.full.ds
    n_ml = sum(1 for u in ds.users if u.startswith('ml:'))
    explicit = int(ds.explicit.sum())
    return {'films': int(eng.catalog.is_film.sum()), 'series': int((~eng.catalog.is_film).sum()),
            'users': ds.nu, 'movielens_users': n_ml, 'app_users': ds.nu - n_ml, 'ratings': explicit,
            'interactions': int(len(ds.u)), 'sparsity': round(1 - len(ds.u) / (ds.nu * ds.ni), 4),
            'mean_rating': round(ds.mu, 3),
            'with_trailer': sum(1 for it in eng.catalog.items if it['trailer']),
            'with_poster': sum(1 for it in eng.catalog.items if it['poster']),
            'split': {'train_ratings': int(len(eng.split_ds.u)), 'test_users': len(eng.test),
                      'eval_users': len(eng.eval_users), 'ranker_users': len(eng.ranker_users)}}


@app.get('/lab/bandits')
def lab_bandits():
    eng = E()
    policy = S().setting('bandit_policy', {'policy': 'thompson', 'epsilon': 0.1})
    out = {}
    for pol in eng.bandit.POLICIES:
        st = eng.bandit.stats(pol, policy.get('epsilon', 0.1))
        out[pol] = {'rounds': st['t'], 'arms': [
            {**eng.catalog.public(a), 'N': int(st['N'][k]), 'S': int(st['S'][k]), 'Q': round(float(st['Q'][k]), 3),
             'ucb': None if not np.isfinite(st['ucb'][k]) else round(float(st['ucb'][k]), 3),
             'alpha': float(st['alpha'][k]), 'beta': float(st['beta'][k])} for k, a in enumerate(eng.bandit.arms)]}
    return {'active': policy, 'policies': out}


class SimIn(BaseModel):
    horizon: int = Field(default=2000, ge=100, le=10000)
    runs: int = Field(default=20, ge=1, le=100)
    epsilon: float = Field(default=0.1, ge=0, le=1)
    arms: int = Field(default=8, ge=2, le=20)


@app.post('/lab/bandits/simulate')
def lab_simulate(data: SimIn):
    """True arm probabilities = like rate (rating ≥ 4) of popular MovieLens films."""
    eng = E()
    ds = eng.full.ds
    candidates = np.argsort(-ds.item_rating_count)[:200]
    rng = np.random.default_rng(1)
    arms = rng.choice(candidates, data.arms, replace=False)
    likes = (ds.O[:, arms] & (ds.R[:, arms] >= LIKE)).sum(0) / ds.item_rating_count[arms]
    curves = simulate(likes.tolist(), data.horizon, data.runs, data.epsilon)
    return {'arms': [{**eng.catalog.public(int(a)), 'p': round(float(q), 3)} for a, q in zip(arms, likes)], **curves}


@app.get('/lab/evaluate')
def lab_evaluation():
    return clean(E().evaluation)


@app.get('/health')
def health():
    return {'status': 'ok'}


# =====================================================================================
# Administration: content, algorithms, home page, training, evaluation, bandits, profiles
# =====================================================================================

ADMIN_PASSWORD = os.environ.get('CINELAB_ADMIN_PASSWORD', '')
SESSION_SECONDS = 12 * 3600
TOKENS: dict[str, float] = {}


def is_admin(authorization):
    token = (authorization or '').removeprefix('Bearer ').strip()
    expiry = TOKENS.get(token)
    if expiry is None:
        return False
    if expiry < time.time():
        TOKENS.pop(token, None)
        return False
    return True


def require_admin(authorization: str | None = Header(None)):
    if not is_admin(authorization):
        raise HTTPException(401, 'Session administrateur requise.')


class LoginIn(BaseModel):
    password: str = Field(max_length=200)


@app.post('/admin/login')
def admin_login(data: LoginIn):
    if not ADMIN_PASSWORD:
        raise HTTPException(503, 'Administration désactivée : définissez CINELAB_ADMIN_PASSWORD.')
    if not hmac.compare_digest(data.password.encode(), ADMIN_PASSWORD.encode()):
        time.sleep(1)  # slows down guessing
        raise HTTPException(401, 'Mot de passe incorrect.')
    token = secrets.token_urlsafe(32)
    TOKENS[token] = time.time() + SESSION_SECONDS
    return {'token': token, 'expires_in': SESSION_SECONDS}


admin = APIRouter(prefix='/admin', dependencies=[Depends(require_admin)])


@admin.post('/logout')
def admin_logout(authorization: str | None = Header(None)):
    TOKENS.pop((authorization or '').removeprefix('Bearer ').strip(), None)
    return {'ok': True}


def profile_names():
    return {p.key: p.name for p in S().profiles()}


@admin.get('/overview')
def admin_overview():
    eng = E()
    act = S().activity(time.time() - 7 * 86400)
    names = profile_names()
    cat = eng.catalog
    recent = []
    for e in act['recent']:
        i = cat.index.get(e['item'])
        recent.append({**e, 'profile': names.get(e['profile_key'], e['profile_key']),
                       'title': cat.items[i]['title'] if i is not None else None})
    ev = eng.evaluation if isinstance(eng.evaluation, dict) else {}
    best = max((r for r in ev.get('results', []) if isinstance(r.get('ndcg'), (int, float))), key=lambda r: r['ndcg'], default=None)
    st = eng.status()
    return clean({
        'catalog': {'films': int(cat.is_film.sum()), 'series': int((~cat.is_film).sum()), 'hidden': int(eng.hidden.sum()),
                    'edited': len(S().setting('title_overrides', {})), 'featured': len(S().setting('featured', [])),
                    'no_trailer': sum(1 for it in cat.items if not it['trailer']),
                    'no_poster': sum(1 for it in cat.items if not it['poster']),
                    'blocked_trailers': len(S().setting('blocked_trailers', {}))},
        'algorithms': {'total': len(ALGOS), 'disabled': sum(1 for a in ALGOS if not eng.enabled(a.id)),
                       'tuned': sum(1 for a in ALGOS if eng.algo_config.get(a.id, {}).get('params'))},
        'training': {'phase': st['phase'], 'ready': st['ready'], 'total': st['total']},
        'profiles': {'total': len(names), 'movielens': sum(1 for k in names if k.startswith('ml:'))},
        'activity': {'all': act['per_type'], 'week': act['recent_types']}, 'recent': recent,
        'evaluation': {'state': ev.get('state'), 'k': ev.get('k'), 'users': ev.get('users'),
                       'best': best and {'name': best['name'], 'ndcg': best['ndcg']}},
        'bandit_policy': S().setting('bandit_policy', {'policy': 'thompson', 'epsilon': 0.1}),
        'home_rows': {'total': len(HOME_ROWS), 'enabled': sum(1 for r in home_rows() if r['enabled'])},
    })


# ---------------- content ----------------

def admin_title(i):
    eng = E()
    cat = eng.catalog
    it = cat.items[i]
    overrides = S().setting('title_overrides', {})
    return {**cat.public(i), 'hidden': bool(eng.hidden[i]), 'edited': it['id'] in overrides,
            'featured': it['id'] in S().setting('featured', []), 'blocked': it['id'] in S().setting('blocked_trailers', {}),
            'ratings': int(eng.full.ds.item_rating_count[i]), 'sitelinks': it['sitelinks']}


@admin.get('/titles')
def admin_titles(q: str = '', kind: str | None = None, status: str = 'all',
                 offset: int = Query(0, ge=0), limit: int = Query(40, ge=1, le=100)):
    eng = E()
    cat = eng.catalog
    overrides = S().setting('title_overrides', {})
    featured = S().setting('featured', [])
    blocked = S().setting('blocked_trailers', {})
    needle = q.strip().lower()
    tests = {
        'all': lambda i, it: True, 'hidden': lambda i, it: eng.hidden[i], 'edited': lambda i, it: it['id'] in overrides,
        'featured': lambda i, it: it['id'] in featured, 'no_trailer': lambda i, it: not it['trailer'],
        'no_poster': lambda i, it: not it['poster'], 'blocked': lambda i, it: it['id'] in blocked,
    }
    test = tests.get(status, tests['all'])
    found = [i for i, it in enumerate(cat.items)
             if (not kind or it['kind'] == kind) and test(i, it)
             and (not needle or needle in it['title'].lower() or needle in (it['title_en'] or '').lower() or needle == it['id'])]
    if status == 'featured':
        found.sort(key=lambda i: featured.index(cat.items[i]['id']))
    else:
        found.sort(key=lambda i: -cat.items[i]['sitelinks'])
    return {'total': len(found), 'items': [admin_title(i) for i in found[offset:offset + limit]]}


def admin_index(item_id):
    i = E().catalog.index.get(item_id)
    if i is None:
        raise HTTPException(404, 'Titre introuvable')
    return i


@admin.get('/titles/{item_id}')
def admin_title_detail(item_id: str):
    i = admin_index(item_id)
    cat = E().catalog
    it = cat.items[i]
    original = getattr(cat, 'original', {}).get(item_id) or {k: it[k] for k in cat.EDITABLE}
    return {**admin_title(i), **{k: it[k] for k in cat.EDITABLE}, 'overview_en': it['overview_en'],
            'directors': it['directors'], 'cast': it['cast'][:8], 'original': original,
            'wiki_fr': wiki_url('fr', it['wiki_fr']), 'wiki_en': wiki_url('en', it['wiki_en'])}


class TitleEdit(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    overview_fr: str | None = Field(default=None, max_length=6000)
    trailer: str | None = Field(default=None, max_length=300)  # an id or a full YouTube link
    poster: str | None = Field(default=None, max_length=1000)
    image: str | None = Field(default=None, max_length=1000)


YOUTUBE_ID = re.compile(r'^[A-Za-z0-9_-]{11}$')


def youtube_id(value):
    value = value.strip()
    match = re.search(r'(?:v=|youtu\.be/|embed/|shorts/)([A-Za-z0-9_-]{11})', value)
    value = match.group(1) if match else value
    if not YOUTUBE_ID.match(value):
        raise HTTPException(422, 'Bande-annonce : identifiant ou lien YouTube invalide.')
    return value


def image_url(value, label):
    value = value.strip()
    if not re.match(r'^https://[^\s"<>]+$', value):
        raise HTTPException(422, f'{label} : une adresse https:// est attendue.')
    return value


@admin.patch('/titles/{item_id}')
def admin_edit_title(item_id: str, data: TitleEdit):
    admin_index(item_id)
    fields = data.model_dump(exclude_unset=True)
    clean_fields = {}
    for k, v in fields.items():
        if v is None or (isinstance(v, str) and not v.strip()):
            if k == 'title':
                raise HTTPException(422, 'Le titre ne peut pas être vide.')
            clean_fields[k] = None if k != 'overview_fr' else ''
        elif k == 'trailer':
            clean_fields[k] = youtube_id(v)
        elif k in ('poster', 'image'):
            clean_fields[k] = image_url(v, 'Affiche' if k == 'poster' else 'Image large')
        else:
            clean_fields[k] = v.strip()
    overrides = S().setting('title_overrides', {})
    overrides[item_id] = {**overrides.get(item_id, {}), **clean_fields}
    S().set_setting('title_overrides', overrides)
    E().catalog.apply_overrides({item_id: overrides[item_id]})
    if 'trailer' in clean_fields:  # a new video gets a fresh chance in the hero
        blocked = S().setting('blocked_trailers', {})
        if blocked.pop(item_id, None) is not None:
            S().set_setting('blocked_trailers', blocked)
    return admin_title_detail(item_id)


@admin.post('/titles/{item_id}/reset')
def admin_reset_title(item_id: str):
    admin_index(item_id)
    overrides = S().setting('title_overrides', {})
    overrides.pop(item_id, None)
    S().set_setting('title_overrides', overrides)
    E().catalog.reset_item(item_id)
    return admin_title_detail(item_id)


class Flag(BaseModel):
    value: bool


@admin.put('/titles/{item_id}/hidden')
def admin_hide_title(item_id: str, data: Flag):
    admin_index(item_id)
    hidden = [h for h in S().setting('hidden_titles', []) if h != item_id] + ([item_id] if data.value else [])
    S().set_setting('hidden_titles', hidden)
    E().set_hidden(hidden)
    return admin_title(admin_index(item_id))


@admin.put('/titles/{item_id}/featured')
def admin_feature_title(item_id: str, data: Flag):
    admin_index(item_id)
    featured = [f for f in S().setting('featured', []) if f != item_id]
    if data.value:
        if len(featured) >= 20:
            raise HTTPException(422, 'La sélection de la rédaction est limitée à 20 titres.')
        featured.append(item_id)
    S().set_setting('featured', featured)
    return admin_title(admin_index(item_id))


class Order(BaseModel):
    ids: list[str] = Field(max_length=20)


@admin.put('/featured')
def admin_featured_order(data: Order):
    current = S().setting('featured', [])
    if sorted(data.ids) != sorted(current):
        raise HTTPException(422, 'La liste doit contenir exactement les titres déjà sélectionnés.')
    S().set_setting('featured', data.ids)
    return {'ids': data.ids}


# ---------------- algorithms ----------------

@admin.get('/algorithms')
def admin_algorithms():
    eng = E()
    used = {}
    for r in home_rows():
        algo = main_algo() if r['algo'] == 'auto' else r['algo']
        if algo:
            used.setdefault(algo, []).append(r['title'])
    policy = S().setting('bandit_policy', {'policy': 'thompson'})['policy']
    used.setdefault(policy, []).append('À découvrir : séries (bandit)')
    out = []
    for a in ALGOS:
        cfg = eng.algo_config.get(a.id, {})
        out.append({'id': a.id, 'name': a.name, 'chapter': a.chapter, 'family': a.family, 'kind': a.kind, 'model': a.model,
                    'simplified': a.simplified, 'enabled': eng.enabled(a.id), 'params': a.params,
                    'values': admin_defaults(a), 'tuned': sorted(cfg.get('params', {})),
                    'model_status': clean(eng.serving.status.get(a.model)) if a.model else None,
                    'used_in': used.get(a.id, [])})
    return {'chapters': [{'id': k, 'title': v} for k, v in CHAPTERS.items()], 'algorithms': out}


class AlgoConfig(BaseModel):
    enabled: bool = True
    params: dict = Field(default_factory=dict)


@admin.put('/algorithms/{algo_id}')
def admin_configure(algo_id: str, data: AlgoConfig):
    algo = REGISTRY.get(algo_id)
    if algo is None:
        raise HTTPException(404, 'Algorithme inconnu')
    try:
        values = algo.defaults(data.params)
    except (ValueError, TypeError) as error:
        raise HTTPException(422, str(error))
    defaults = algo.defaults()
    changed = {k: v for k, v in values.items() if k in data.params and v != defaults[k]}
    if not data.enabled and algo_id == S().setting('bandit_policy', {'policy': 'thompson'})['policy']:
        raise HTTPException(422, 'C’est la politique de bandit active : choisissez-en une autre avant de la désactiver.')
    config = dict(E().algo_config)
    entry = {**({'enabled': False} if not data.enabled else {}), **({'params': changed} if changed else {})}
    if entry:
        config[algo_id] = entry
    else:
        config.pop(algo_id, None)
    S().set_setting('algo_config', config)
    E().algo_config = config
    return {'id': algo_id, 'enabled': data.enabled, 'values': admin_defaults(algo), 'tuned': sorted(changed)}


# ---------------- home page ----------------

@admin.get('/home-rows')
def admin_home_rows():
    choices = [{'id': a.id, 'name': a.name, 'chapter': a.chapter} for a in ALGOS if a.kind != 'bandit']
    return {'rows': home_rows(), 'types': ROW_TYPES, 'algorithms': [{'id': 'auto', 'name': 'Automatique (LTR, sinon hybride adaptatif)', 'chapter': 7}] + choices}


class RowConfig(BaseModel):
    id: str
    title: str = Field(min_length=1, max_length=120)
    algo: str | None = None
    enabled: bool = True


@admin.put('/home-rows')
def admin_set_home_rows(rows: list[RowConfig]):
    defaults = {d['id']: d for d in HOME_ROWS}
    if sorted(r.id for r in rows) != sorted(defaults):
        raise HTTPException(422, 'Chaque rangée doit apparaître une fois.')
    saved = []
    for r in rows:
        d = defaults[r.id]
        algo = None
        if d['type'] in ('algo', 'genres') and r.algo and r.algo != d['algo']:
            if r.algo != 'auto' and (r.algo not in REGISTRY or REGISTRY[r.algo].kind == 'bandit'):
                raise HTTPException(422, f'Algorithme invalide pour « {r.title} ».')
            if r.algo == 'auto' and d['type'] != 'algo':
                raise HTTPException(422, 'Le mode automatique ne s’applique qu’aux rangées simples.')
            algo = r.algo
        saved.append({'id': r.id, 'title': r.title.strip(), 'algo': algo, 'enabled': r.enabled})
    S().set_setting('home_rows', saved)
    return admin_home_rows()


@admin.delete('/home-rows')
def admin_reset_home_rows():
    S().set_setting('home_rows', [])
    return admin_home_rows()


# ---------------- training, evaluation, bandits ----------------

@admin.post('/retrain')
def admin_retrain():
    E().retrain()
    return {'ok': True}


class EvalIn(BaseModel):
    algos: list[str] = Field(default_factory=list)
    k: int = Field(default=10, ge=1, le=50)
    users: int = Field(default=150, ge=10, le=400)


@admin.post('/evaluate')
def admin_evaluate(data: EvalIn):
    ids = [a for a in (data.algos or [a.id for a in ALGOS]) if a in REGISTRY and REGISTRY[a].kind == 'ranking']
    return evaluation.start(E(), ids, data.k, data.users)


class PolicyIn(BaseModel):
    policy: str
    epsilon: float = Field(default=0.1, ge=0, le=1)


@admin.put('/bandits/policy')
def admin_set_policy(data: PolicyIn):
    if data.policy not in ('epsilon_greedy', 'ucb1', 'thompson'):
        raise HTTPException(422, 'Politique inconnue')
    if not E().enabled(data.policy):
        raise HTTPException(422, 'Cette politique est désactivée dans l’onglet Algorithmes.')
    S().set_setting('bandit_policy', data.model_dump())
    return data.model_dump()


@admin.post('/bandits/reset')
def admin_reset_bandits():
    S().delete_events(('bandit_impression', 'bandit_click'))
    E().bandit = E()._load_bandit()
    return {'ok': True}


# ---------------- profiles ----------------

@admin.get('/profiles')
def admin_profiles():
    act = S().activity(time.time())
    return [{**profile_json(p), 'ratings_app': act['ratings'].get(p.key, 0), 'events': act['events'].get(p.key, 0),
             'list': act['lists'].get(p.key, 0), 'created_at': p.created_at} for p in S().profiles()]


@admin.post('/profiles/{pid}/reset')
def admin_reset_profile(pid: int):
    p = get_profile(pid)
    S().clear_history(p.key)
    E().forget(p.key)
    return profile_json(p)


@admin.delete('/profiles/{pid}', status_code=204)
def admin_delete_profile(pid: int):
    delete_profile(pid)


app.include_router(admin)

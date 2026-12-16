"""Catalogue, interaction datasets (full / temporal split) and shared ranking helpers."""
import csv
import json
import os
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.environ.get('CINELAB_DATA') or Path(__file__).resolve().parent.parent / 'data')
DAY = 86400.0
LIKE = 4.0            # relevance threshold used by evaluation (rating >= 4)
POSITIVE = 3.5        # implicit-positive threshold for BPR, WARP, neural models
NEGATIVE = 2.0
GENRES_FR = {
    'Action': 'Action', 'Adventure': 'Aventure', 'Animation': 'Animation', 'Children': 'Famille',
    'Comedy': 'Comédie', 'Crime': 'Policier', 'Documentary': 'Documentaire', 'Drama': 'Drame',
    'Fantasy': 'Fantastique', 'Film-Noir': 'Film noir', 'Horror': 'Horreur', 'Musical': 'Comédie musicale',
    'Mystery': 'Mystère', 'Romance': 'Romance', 'Sci-Fi': 'Science-fiction', 'Thriller': 'Thriller',
    'War': 'Guerre', 'Western': 'Western',
}


class Catalog:
    def __init__(self, items):
        self.items = items
        self.n = len(items)
        self.ids = [it['id'] for it in items]
        self.index = {id_: i for i, id_ in enumerate(self.ids)}
        self.is_film = np.array([it['kind'] == 'film' for it in items])
        self.genres = sorted({g for it in items for g in it['genres']})
        self.G = np.zeros((self.n, len(self.genres)), dtype=np.float32)
        for i, it in enumerate(items):
            for g in it['genres']:
                self.G[i, self.genres.index(g)] = 1
        self.year = np.array([it['year'] or np.nan for it in items], dtype=float)
        self.sitelinks = np.array([it['sitelinks'] for it in items], dtype=float)

    @classmethod
    def load(cls):
        return cls(json.loads((DATA_DIR / 'catalog.json').read_text(encoding='utf-8')))

    EDITABLE = ('title', 'overview_fr', 'trailer', 'poster', 'image')

    def apply_overrides(self, overrides):
        """Administrator edits, applied on top of the prepared catalogue (originals kept for reset)."""
        if not hasattr(self, 'original'):
            self.original = {}
        for item_id, fields in overrides.items():
            i = self.index.get(item_id)
            if i is None:
                continue
            it = self.items[i]
            base = self.original.setdefault(item_id, {k: it[k] for k in self.EDITABLE})
            for k in self.EDITABLE:
                it[k] = fields[k] if k in fields else base[k]

    def reset_item(self, item_id):
        base = getattr(self, 'original', {}).pop(item_id, None)
        if base:
            self.items[self.index[item_id]].update(base)

    def public(self, i, score=None, reason=None):
        it = self.items[i]
        row = {k: it[k] for k in ('id', 'kind', 'title', 'title_en', 'year', 'end_year', 'genres', 'poster', 'image',
                                    'trailer', 'duration', 'seasons')}
        row['genres_fr'] = [GENRES_FR.get(g, g) for g in it['genres']]
        if score is not None:
            row['score'] = None if score is None or not np.isfinite(score) else round(float(score), 4)
        if reason:
            row['reason'] = reason
        return row


def load_movielens_ratings(catalog, anchor):
    """MovieLens ratings with timestamps shifted so that the last rating happened at `anchor`."""
    rows = list(csv.DictReader(open(DATA_DIR / 'ratings.csv', encoding='utf-8')))
    ts = np.array([float(r['ts']) for r in rows])
    shift = anchor - ts.max()
    return [(f"ml:{r['user']}", catalog.index[r['item']], float(r['rating']), 1.0, t + shift) for r, t in zip(rows, ts)]


class Dataset:
    """A set of (user, item, rating|nan, implicit count, timestamp) records, one per pair."""

    def __init__(self, catalog, records, now, name='full'):
        self.catalog, self.now, self.name = catalog, now, name
        merged = {}
        for user, item, rating, count, t in records:
            old = merged.get((user, item))
            if old is None:
                merged[(user, item)] = [rating, count, t]
            else:
                if rating == rating:  # not nan: latest explicit rating wins
                    old[0] = rating
                old[1] += count
                old[2] = max(old[2], t)
        self.users = sorted({u for u, _ in merged})
        self.uindex = {u: k for k, u in enumerate(self.users)}
        keys = list(merged)
        self.u = np.array([self.uindex[u] for u, _ in keys], dtype=np.int32)
        self.i = np.array([i for _, i in keys], dtype=np.int32)
        vals = np.array([merged[k] for k in keys], dtype=float).reshape(-1, 3)
        self.r, self.c, self.t = vals[:, 0], vals[:, 1], vals[:, 2]
        self.nu, self.ni = len(self.users), catalog.n

    # ---- derived matrices (computed lazily, views are immutable) ----
    @cached_property
    def explicit(self):
        return ~np.isnan(self.r)

    @cached_property
    def R(self):
        R = np.zeros((self.nu, self.ni), dtype=np.float32)
        m = self.explicit
        R[self.u[m], self.i[m]] = self.r[m]
        return R

    @cached_property
    def O(self):
        O = np.zeros((self.nu, self.ni), dtype=bool)
        m = self.explicit
        O[self.u[m], self.i[m]] = True
        return O

    @cached_property
    def B(self):
        B = np.zeros((self.nu, self.ni), dtype=bool)
        B[self.u, self.i] = True
        return B

    @cached_property
    def A(self):
        """Implicit intensity: one event per rating + app events (plays, list, clicks)."""
        A = np.zeros((self.nu, self.ni), dtype=np.float32)
        A[self.u, self.i] = self.c
        return A

    @cached_property
    def P(self):
        """Positive feedback: rating >= 3.5, or implicit-only interaction."""
        P = np.zeros((self.nu, self.ni), dtype=bool)
        m = np.where(np.isnan(self.r), True, self.r >= POSITIVE)
        P[self.u[m], self.i[m]] = True
        return P

    @cached_property
    def mu(self):
        return float(self.r[self.explicit].mean()) if self.explicit.any() else 3.5

    @cached_property
    def user_mean(self):
        n = self.O.sum(1)
        return np.where(n > 0, self.R.sum(1) / np.maximum(n, 1), self.mu).astype(np.float32)

    @cached_property
    def item_count(self):
        return self.B.sum(0).astype(float)

    @cached_property
    def item_rating_count(self):
        return self.O.sum(0).astype(float)

    @cached_property
    def item_mean(self):
        n = self.item_rating_count
        return np.where(n > 0, self.R.sum(0) / np.maximum(n, 1), np.nan)

    def history(self, uidx):
        m = self.u == uidx
        order = np.argsort(self.t[m], kind='stable')
        return self.i[m][order], self.r[m][order], self.c[m][order], self.t[m][order]

    def fingerprint(self):
        h = np.array([self.nu, self.ni, len(self.u), float(np.nansum(self.r)), float(self.c.sum())])
        return f'{self.name}-' + '-'.join(f'{v:.6g}' for v in h)


@dataclass
class Ctx:
    """Everything an algorithm may know about the target user at decision time."""
    key: str
    uidx: int | None
    items: np.ndarray
    ratings: np.ndarray
    counts: np.ndarray
    ts: np.ndarray
    now: float
    exclude: np.ndarray
    declared: list = field(default_factory=list)
    allowed: np.ndarray | None = None

    @property
    def pos_mask(self):
        return np.where(np.isnan(self.ratings), self.counts > 0, self.ratings >= POSITIVE)

    @property
    def neg_mask(self):
        return ~np.isnan(self.ratings) & (self.ratings <= NEGATIVE)

    @property
    def n(self):
        return len(self.items)


def make_ctx(ds, key, declared=(), extra_exclude=None, allowed=None):
    uidx = ds.uindex.get(key)
    if uidx is None:
        empty = np.array([], dtype=np.int32)
        items, ratings, counts, ts = empty, np.array([]), np.array([]), np.array([])
    else:
        items, ratings, counts, ts = ds.history(uidx)
    exclude = np.zeros(ds.ni, dtype=bool)
    exclude[items] = True
    if extra_exclude is not None:
        exclude |= extra_exclude
    return Ctx(key, uidx, items, ratings, counts, ts, ds.now, exclude, list(declared), allowed)


@dataclass
class Out:
    scores: np.ndarray | None = None      # dense scores, nan = the method cannot score this item
    ranked: list | None = None            # explicit order (MMR, RRF, bandits, cascade…)
    rank_scores: list | None = None
    info: dict = field(default_factory=dict)


def admissible(ctx, n):
    ok = ~ctx.exclude
    if ctx.allowed is not None:
        ok &= ctx.allowed
    return ok if ok.shape[0] == n else np.ones(n, dtype=bool)


def top_k(out, ctx, k):
    """Returns [(item, score)] — excludes seen items, respects the candidate universe."""
    ok = admissible(ctx, len(ctx.exclude))
    if out.ranked is not None:
        scores = out.rank_scores or [None] * len(out.ranked)
        return [(i, s) for i, s in zip(out.ranked, scores) if ok[i]][:k]
    s = np.where(ok & np.isfinite(out.scores), out.scores, -np.inf)
    k = min(k, int(np.isfinite(s).sum()))
    if k <= 0:
        return []
    idx = np.argpartition(-s, k - 1)[:k]
    idx = idx[np.lexsort((idx, -s[idx]))]
    return [(int(i), float(s[i])) for i in idx]


def minmax(scores, mask):
    """Min-max on admissible, defined values; a constant source is disabled (returns None)."""
    vals = scores[mask & np.isfinite(scores)]
    if vals.size == 0 or vals.max() - vals.min() < 1e-12:
        return None
    return (scores - vals.min()) / (vals.max() - vals.min())


def zscore(scores, mask):
    vals = scores[mask & np.isfinite(scores)]
    if vals.size < 2 or vals.std() < 1e-12:
        return None
    return (scores - vals.mean()) / vals.std()


def normalize_rows(X):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(norms == 0, 1, norms)


def mmr(relevance, sim_fn, candidates, k, lam):
    """MMR(i|S) = λ·rel(i) − (1−λ)·max_{j∈S} sim(i,j); first item by relevance."""
    cand = [int(c) for c in candidates]
    chosen, chosen_scores = [], []
    if not cand:
        return chosen, chosen_scores
    max_sim = np.zeros(len(cand))
    rel = np.array([relevance[c] for c in cand])
    alive = np.ones(len(cand), dtype=bool)
    for step in range(min(k, len(cand))):
        val = lam * rel - (1 - lam) * max_sim if step else rel.copy()
        val = np.where(alive, val, -np.inf)
        best = int(np.argmax(val))
        chosen.append(cand[best])
        chosen_scores.append(float(val[best]))
        alive[best] = False
        sims = sim_fn(cand[best], cand)
        max_sim = np.maximum(max_sim, np.clip(sims, 0, None))
    return chosen, chosen_scores

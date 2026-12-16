"""Component scores shared by learning-to-rank (ch. 6) and hybrids (ch. 7)."""
import numpy as np

from ..core import Out, admissible, top_k
from . import baselines, content, neighbors

ITEM_KNN = {'k': 30, 'shrink': 10, 'min_contrib': 1}


def components(ctx, env):
    """Each component returns dense scores with nan when it cannot score an item (a_m(u,i) = 0)."""
    memo = getattr(ctx, '_components', None)
    if memo is not None:
        return memo
    nan = np.full(env.ds.ni, np.nan)
    c = content.tfidf(ctx, env, {})
    e = content.embeddings(ctx, env, {})
    knn = neighbors.item_knn(ctx, env, ITEM_KNN)
    ials = env.models.get_or_none('ials')
    mf = env.models.get_or_none('mf_sgd')
    G = env.ds.catalog.G
    items, w = content.history_weights(ctx)
    gprof = content.weighted_profile(env.feats.Gn, items, w)
    comps = {
        'content': nan if c.info.get('fallback') else c.scores,
        'embedding': nan if e.info.get('fallback') else e.scores,
        'item_knn': knn.scores,
        'ials': ials.scores(ctx, env, {}).scores if ials else nan,
        'mf': mf.scores(ctx, env, {}).scores if mf else nan,
        'popularity': baselines.popularity(ctx, env, {}).scores,
        'bayes': baselines.bayes_mean(ctx, env, {'m': 20}).scores,
        'decay': baselines.decay(ctx, env, {'half_life': 90}).scores,
        'genre': env.feats.Gn @ gprof if gprof is not None else nan,
    }
    ctx._components = comps
    return comps


FEATURES = ['content', 'embedding', 'item_knn', 'item_knn_absent', 'ials', 'ials_absent', 'mf', 'log_popularity',
            'bayes', 'log_decay', 'genre', 'log_history', 'is_series']


def candidates(ctx, env, n_content=100, n_cf=100, n_pop=50):
    """C = C_content ∪ C_CF ∪ C_popularity (admissible items only)."""
    comps = components(ctx, env)
    pools = {}
    for name, n in (('content', n_content), ('embedding', n_content // 2), ('ials', n_cf), ('item_knn', n_cf // 2), ('popularity', n_pop)):
        s = comps[name]
        if np.isfinite(s).any():
            pools[name] = [i for i, _ in top_k(Out(scores=s), ctx, n)]
    union = list(dict.fromkeys(i for lst in pools.values() for i in lst))
    return np.array(union, dtype=np.int64), {k: len(v) for k, v in pools.items()}


def feature_matrix(ctx, env, cand):
    comps = components(ctx, env)
    mu_u = float(np.nanmean(ctx.ratings)) if ctx.n and np.isfinite(ctx.ratings).any() else env.ds.mu

    def col(name, fill):
        v = comps[name][cand]
        return np.where(np.isfinite(v), v, fill)
    knn, ials = comps['item_knn'][cand], comps['ials'][cand]
    X = np.column_stack([
        col('content', 0), col('embedding', 0), np.where(np.isfinite(knn), knn, mu_u), ~np.isfinite(knn),
        np.where(np.isfinite(ials), ials, 0), ~np.isfinite(ials), col('mf', mu_u),
        np.log1p(comps['popularity'][cand]), comps['bayes'][cand], np.log1p(comps['decay'][cand]), col('genre', 0),
        np.full(len(cand), np.log1p(ctx.n)), ~env.ds.catalog.is_film[cand],
    ]).astype(np.float64)
    return X


def normalized(ctx, env, names, how='minmax'):
    """Per-user, per-component normalisation on admissible items; constant sources are disabled."""
    from ..core import minmax, zscore
    comps = components(ctx, env)
    ok = admissible(ctx, env.ds.ni)
    out = {}
    for name in names:
        s = comps[name]
        t = (minmax if how == 'minmax' else zscore)(s, ok)
        if t is not None:
            out[name] = t
    return out

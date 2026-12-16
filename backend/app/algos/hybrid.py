"""Chapter 7 — hybrid recommender systems."""
import numpy as np

from ..core import Out, admissible, mmr, top_k
from .components import candidates, components, feature_matrix, normalized


def _fuse(ctx, env, weights, how):
    """S(u,i) = Σ a_m w_m s̃_m / Σ a_m w_m (local renormalisation when a component is missing)."""
    norm = normalized(ctx, env, list(weights), how)
    num, den = np.zeros(env.ds.ni), np.zeros(env.ds.ni)
    for name, s in norm.items():
        avail = np.isfinite(s)
        num += np.where(avail, weights[name] * s, 0)
        den += np.where(avail, weights[name], 0)
    scores = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    return Out(scores=scores, info={'weights': {k: round(v, 3) for k, v in weights.items()}, 'active': list(norm),
                                    'normalisation': how, '_norm': norm})


def weighted(ctx, env, p):
    w = {'content': p['w_content'], p['cf']: p['w_cf'], 'popularity': p['w_pop']}
    return _fuse(ctx, env, w, p['normalization'])


def switching(ctx, env, p):
    n = int(ctx.pos_mask.sum())
    comps = components(ctx, env)
    use = 'content' if n < p['threshold'] else p['cf']
    s = comps[use]
    if not np.isfinite(s).any():
        use, s = 'popularity', comps['popularity']
    return Out(scores=s.copy(), info={'history': n, 'engine': use})


def adaptive(ctx, env, p):
    """g(n) = n/(n+τ) ; w_CF = 0.9 g ; w_content = 0.9 (1 − g) ; w_pop = 0.1."""
    n = int(ctx.pos_mask.sum())
    g = n / (n + p['tau'])
    out = _fuse(ctx, env, {'content': 0.9 * (1 - g), p['cf']: 0.9 * g, 'popularity': 0.1}, 'minmax')
    out.info['g'] = round(g, 3)
    out.info['history'] = n
    return out


def rrf(ctx, env, p):
    """RRF(i) = Σ_m 1/(k + r_m(i)), ranks from 1, an absent item contributes 0."""
    comps = components(ctx, env)
    score, lists = {}, {}
    for name in ('content', 'ials', 'item_knn', 'popularity'):
        ranked = top_k(Out(scores=comps[name]), ctx, p['depth']) if np.isfinite(comps[name]).any() else []
        lists[name] = len(ranked)
        for rank, (i, _) in enumerate(ranked, 1):
            score[i] = score.get(i, 0.0) + 1.0 / (p['k'] + rank)
    order = sorted(score, key=lambda i: (-score[i], i))
    return Out(ranked=order, rank_scores=[score[i] for i in order], info={'lists': lists, 'k': p['k']})


def cascade(ctx, env, p):
    """Stage 1: CF predicted rating rounded to buckets; stage 2: content breaks ties inside a bucket."""
    comps = components(ctx, env)
    primary, secondary = comps['item_knn'], np.nan_to_num(comps['content'], nan=0.0)
    ok = admissible(ctx, env.ds.ni) & np.isfinite(primary)
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return Out(scores=comps['popularity'].copy(), info={'fallback': 'popularity'})
    bucket = np.floor(primary[idx] / p['step'])
    order = idx[np.lexsort((idx, -secondary[idx], -bucket))]
    return Out(ranked=order.tolist(), rank_scores=primary[order].tolist(), info={'step': p['step']})


def pipeline(ctx, env, p):
    """Candidate generation (union) → LambdaMART → MMR diversification → final list."""
    rankers = env.models.get('rankers')
    cand, pools = candidates(ctx, env)
    if len(cand) == 0:
        return Out(ranked=[], info={'candidates': 0})
    s = rankers.score('lambdamart', feature_matrix(ctx, env, cand))
    s = (s - s.min()) / max(s.max() - s.min(), 1e-9)
    order = np.argsort(-s)[:p['pool']]
    E = env.feats.E
    rel = {int(cand[o]): float(s[o]) for o in order}
    chosen, values = mmr(rel, lambda a, cs: E[cs] @ E[a], list(rel), p['k_final'], p['lambda'])
    return Out(ranked=chosen, rank_scores=values, info={'candidates': int(len(cand)), 'pools': pools, 'lambda': p['lambda']})


LABELS = {'content': 'contenu', 'embedding': 'sémantique', 'ials': 'collaboratif (ALS implicite)', 'item_knn': 'item-KNN',
          'mf': 'factorisation', 'popularity': 'popularité'}


def explain(out, item):
    norm = out.info.get('_norm')
    if not norm:
        return None
    parts = []
    for name, s in norm.items():
        w = out.info['weights'].get(name, 0)
        if np.isfinite(s[item]) and w > 0:
            parts.append((w * s[item], LABELS.get(name, name)))
    parts.sort(reverse=True)
    return 'Surtout : ' + ', '.join(f'{label} ({v:.2f})' for v, label in parts[:2]) if parts else None

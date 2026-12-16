"""Chapter 3 — content-based recommendation."""
import numpy as np
from scipy import sparse

from ..core import DAY, GENRES_FR, Out, admissible, mmr, top_k
from . import baselines


def history_weights(ctx, half_life=None):
    """w_ui = rating − 3 for liked items (3.5 → 0.5, 5 → 2); 1 for implicit plays/list; optional recency decay."""
    pos = ctx.pos_mask
    items = ctx.items[pos]
    w = np.where(np.isnan(ctx.ratings[pos]), 1.0, ctx.ratings[pos] - 3.0)
    if half_life:
        w = w * 2.0 ** (-np.clip(ctx.now - ctx.ts[pos], 0, None) / (half_life * DAY))
    return items, w


def weighted_profile(M, items, w):
    """p̃ = Σ w x_i / Σ w ; p = p̃ / ‖p̃‖."""
    if len(items) == 0 or w.sum() <= 0:
        return None
    if sparse.issparse(M):
        vec = np.asarray(M[items].T @ w).ravel() / w.sum()
    else:
        vec = (M[items] * w[:, None]).sum(0) / w.sum()
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else None


def declared_text(ctx):
    return ' '.join(g + ' ' + GENRES_FR.get(g, '') for g in ctx.declared)


def declared_vector(ctx, env):
    """Declared interests (onboarding genres) projected in the TF-IDF space: the « q » of Rocchio."""
    if not ctx.declared:
        return None
    v = env.feats.vectorizer.transform([declared_text(ctx)]).toarray().ravel()
    n = np.linalg.norm(v)
    return v / n if n > 0 else None


def _score(M, profile):
    return np.asarray(M @ profile).ravel()


def _fallback(ctx, env, reason):
    out = baselines.popularity(ctx, env, {})
    out.info.update({'fallback': 'popularity', 'reason': reason})
    return out


def tfidf(ctx, env, p, half_life=None):
    items, w = history_weights(ctx, half_life)
    prof = weighted_profile(env.feats.X, items, w)
    source = 'history'
    if prof is None:
        prof, source = declared_vector(ctx, env), 'declared'
    if prof is None:
        return _fallback(ctx, env, 'Profil vide : aucun contenu apprécié ni centre d’intérêt déclaré.')
    s = _score(env.feats.X, prof)
    if s.max() <= 0:
        return _fallback(ctx, env, 'Aucun terme du profil ne recoupe le vocabulaire.')
    return Out(scores=s, info={'profile_source': source, 'profile': prof})


def tfidf_profile(ctx, env, p):
    return tfidf(ctx, env, p)


def tfidf_recency(ctx, env, p):
    return tfidf(ctx, env, p, half_life=p['half_life'])


def rocchio(ctx, env, p):
    """p̃ = α q + β mean(x_i, i∈H⁺) − γ mean(x_j, j∈H⁻)."""
    X = env.feats.X
    pos, neg = ctx.items[ctx.pos_mask], ctx.items[ctx.neg_mask]
    vec = np.zeros(X.shape[1])
    q = declared_vector(ctx, env)
    if q is not None:
        vec += p['alpha'] * q
    if len(pos):
        vec += p['beta'] * np.asarray(X[pos].mean(0)).ravel()
    if len(neg):
        vec -= p['gamma'] * np.asarray(X[neg].mean(0)).ravel()
    if not np.any(vec > 0):
        return _fallback(ctx, env, 'Profil Rocchio sans composante positive.')
    vec /= np.linalg.norm(vec)
    return Out(scores=_score(X, vec), info={'positives': int(len(pos)), 'negatives': int(len(neg)), 'profile': vec})


def blocks(ctx, env, p):
    """x_i = [√λt t_i ; √λg g_i ; √λa a_i] — weights renormalised to sum to 1."""
    total = p['lambda_text'] + p['lambda_genres'] + p['lambda_attributes']
    if total <= 0:
        raise ValueError('Au moins un poids doit être positif.')
    lt, lg, la = (p['lambda_text'] / total, p['lambda_genres'] / total, p['lambda_attributes'] / total)
    M = env.feats.blocks(lt, lg, la)
    items, w = history_weights(ctx)
    prof = weighted_profile(M, items, w)
    if prof is None:
        return _fallback(ctx, env, 'Profil vide pour la combinaison de blocs.')
    return Out(scores=_score(M, prof), info={'weights': {'texte': lt, 'genres': lg, 'attributs': la}})


def embeddings(ctx, env, p):
    E = env.feats.E
    items, w = history_weights(ctx)
    prof = weighted_profile(E, items, w)
    source = 'history'
    if prof is None and ctx.declared:
        q = env.feats.encode_query(declared_text(ctx))
        prof, source = q, 'declared'
    if prof is None:
        return _fallback(ctx, env, 'Profil vide : aucun contenu apprécié ni centre d’intérêt déclaré.')
    return Out(scores=np.clip(E @ prof, 0, None), info={'profile_source': source, 'embedding': env.feats.embedding_kind})


def diversified(ctx, env, p):
    """MMR re-ranking of the best `pool` candidates of a content relevance (embeddings similarity between items)."""
    base = embeddings(ctx, env, p) if p['base'] == 'embeddings' else tfidf(ctx, env, p)
    if base.info.get('fallback'):
        return base
    ranked = top_k(base, ctx, p['pool'])
    E = env.feats.E
    rel = {i: s for i, s in ranked}
    chosen, values = mmr(rel, lambda a, cands: E[cands] @ E[a], [i for i, _ in ranked], p['k_mmr'], p['lambda'])
    return Out(ranked=chosen, rank_scores=values, info={'base': p['base'], 'lambda': p['lambda']})


def similar_items(env, item, k, kind=None):
    """Item-to-item content similarity (embeddings) used for « Titres similaires »."""
    E = env.feats.E
    s = E @ E[item]
    s[item] = -np.inf
    if kind is not None:
        s[~(env.ds.catalog.is_film if kind == 'film' else ~env.ds.catalog.is_film)] = -np.inf
    idx = np.argsort(-s)[:k]
    return [(int(i), float(s[i])) for i in idx]


def explain(ctx, env, item, out):
    prof = out.info.get('profile')
    if prof is not None:
        terms = env.feats.top_terms(prof, item)
        if terms:
            return 'Termes communs avec vos goûts : ' + ', '.join(terms)
    items, w = history_weights(ctx)
    if len(items):
        E = env.feats.E
        j = items[int(np.argmax(E[items] @ E[item]))]
        return f"Proche de « {env.ds.catalog.items[j]['title']} »"
    return None


def search(env, query, k=30):
    """Hybrid search: TF-IDF lexical match + semantic match + title boost."""
    q = query.strip().lower()
    lex = np.asarray(env.feats.X @ env.feats.vectorizer.transform([q]).T.toarray()).ravel()
    s = lex.copy()
    qe = env.feats.encode_query(query)
    if qe is not None:
        s = 0.5 * lex / max(lex.max(), 1e-9) + 0.5 * np.clip(env.feats.E @ qe, 0, None)
    titles = [it['title'].lower() + ' | ' + it['title_en'].lower() for it in env.ds.catalog.items]
    s += np.array([1.0 if q and q in t else 0.0 for t in titles])
    idx = np.argsort(-s)[:k]
    return [(int(i), float(s[i])) for i in idx if s[i] > 0.05]

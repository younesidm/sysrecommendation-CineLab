"""Chapter 4 — neighbourhood collaborative filtering."""
import numpy as np

from ..core import Out


def _target(ctx, ni):
    m = ~np.isnan(ctx.ratings)
    r, o = np.zeros(ni, np.float32), np.zeros(ni, bool)
    r[ctx.items[m]], o[ctx.items[m]] = ctx.ratings[m], True
    mu_u = float(ctx.ratings[m].mean()) if m.any() else None
    return r, o, mu_u


# ---------------- User-KNN (Pearson on common items) ----------------

def user_similarities(ctx, env, n_min, shrink):
    """Pearson on the intersection, support ≥ n_min, s̃ = n/(n+λ)·s."""
    ds = env.ds
    r, o, _ = _target(ctx, ds.ni)
    Of, of = env.cache('Of', lambda: ds.O.astype(np.float32)), o.astype(np.float32)
    R, R2 = ds.R, env.cache('R2', lambda: ds.R * ds.R)
    n = Of @ of
    su, sv = Of @ r, R @ of
    su2, sv2, suv = Of @ (r * r), R2 @ of, R @ r
    nn = np.maximum(n, 1)
    cov = suv - su * sv / nn
    den = np.sqrt(np.clip(su2 - su ** 2 / nn, 0, None) * np.clip(sv2 - sv ** 2 / nn, 0, None))
    s = np.divide(cov, den, out=np.zeros_like(cov), where=den > 1e-9)
    s[n < n_min] = 0
    s *= n / (n + shrink)
    if ctx.uidx is not None and ctx.uidx < len(s):
        s[ctx.uidx] = 0
    return s, n


def user_knn_predict(ctx, env, p):
    ds = env.ds
    _, _, mu_u = _target(ctx, ds.ni)
    mu_u = ds.mu if mu_u is None else mu_u
    s, _ = user_similarities(ctx, env, p['n_min'], p['shrink'])
    order = np.argsort(-s)
    order = order[s[order] > 0]
    if len(order) == 0:
        return np.full(ds.ni, np.nan), np.zeros(ds.ni), mu_u, order
    Osub = ds.O[order]
    use = Osub & (np.cumsum(Osub, axis=0) <= p['k'])
    w = s[order][:, None] * use
    num = (w * (ds.R[order] - ds.user_mean[order][:, None])).sum(0)
    den = w.sum(0)
    pred = np.where(den > 0, mu_u + num / np.maximum(den, 1e-12), np.nan)
    return np.clip(pred, 0.5, 5.0), use.sum(0), mu_u, order


def user_knn(ctx, env, p):
    pred, contrib, mu_u, order = user_knn_predict(ctx, env, p)
    if len(order) == 0:
        return Out(scores=np.full(env.ds.ni, np.nan), info={'fallback': 'aucun voisin admissible', 'neighbours': 0})
    scores = np.where(contrib >= p['min_contrib'], pred, np.nan)
    return Out(scores=scores, info={'neighbours': int(len(order)), 'mu_u': round(mu_u, 3), 'contrib': contrib})


def user_knn_ratings(ctx, env, p, items):
    """Rating prediction with the course fallback: user mean → item mean → global mean."""
    pred, _, mu_u, _ = user_knn_predict(ctx, env, p)
    out = pred[items]
    item_mean = env.ds.item_mean[items]
    has_user = (~np.isnan(ctx.ratings)).any()
    fallback = mu_u if has_user else np.where(np.isnan(item_mean), env.ds.mu, item_mean)
    return np.clip(np.where(np.isnan(out), fallback, out), 0.5, 5.0)


# ---------------- Item-KNN (adjusted cosine) ----------------

def item_similarity(env, shrink):
    def build():
        ds = env.ds
        Of = ds.O.astype(np.float32)
        E = (ds.R - ds.user_mean[:, None]) * Of        # e_ui = r_ui − μ_u (user-centred residuals)
        num = E.T @ E
        sq = (E * E).T @ Of                             # Σ_{u∈U_ij} e_ui²  (row i, column j)
        den = np.sqrt(sq * sq.T)
        S = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-9)
        C = Of.T @ Of
        S *= C / (C + shrink)
        np.fill_diagonal(S, 0)
        return S.astype(np.float32)
    return env.cache(f'item_sim_{shrink}', build)


def item_knn_predict(ctx, env, p):
    ds = env.ds
    m = ~np.isnan(ctx.ratings)
    J, rj = ctx.items[m], ctx.ratings[m]
    mu_u = float(rj.mean()) if len(rj) else ds.mu
    if len(J) == 0:
        return np.full(ds.ni, np.nan), np.zeros(ds.ni), mu_u
    S = item_similarity(env, p['shrink'])[:, J]
    S = np.where(S > 0, S, 0)
    if len(J) > p['k']:
        idx = np.argpartition(-S, p['k'] - 1, axis=1)[:, :p['k']]
        S_top, r_top = np.take_along_axis(S, idx, 1), (rj - mu_u)[idx]
    else:
        S_top, r_top = S, np.broadcast_to(rj - mu_u, S.shape)
    den = S_top.sum(1)
    pred = np.where(den > 0, mu_u + (S_top * r_top).sum(1) / np.maximum(den, 1e-12), np.nan)
    return np.clip(pred, 0.5, 5.0), (S_top > 0).sum(1), mu_u


def item_knn(ctx, env, p):
    pred, contrib, mu_u = item_knn_predict(ctx, env, p)
    scores = np.where(contrib >= p['min_contrib'], pred, np.nan)
    return Out(scores=scores, info={'mu_u': round(mu_u, 3), 'contrib': contrib})


def item_knn_ratings(ctx, env, p, items):
    pred, _, mu_u = item_knn_predict(ctx, env, p)
    out = pred[items]
    return np.clip(np.where(np.isnan(out), mu_u, out), 0.5, 5.0)


def explain_item_knn(ctx, env, item, p):
    m = ctx.pos_mask & ~np.isnan(ctx.ratings)
    J = ctx.items[m]
    if len(J) == 0:
        return None
    sims = item_similarity(env, p['shrink'])[item, J]
    j = int(J[int(np.argmax(sims))])
    if sims.max() <= 0:
        return None
    return f"Parce que vous avez aimé « {env.ds.catalog.items[j]['title']} »"


# ---------------- Co-occurrence (implicit feedback) ----------------

def cooccurrence(env, measure, min_support):
    def build():
        ds = env.ds
        Bf = ds.B.astype(np.float32)
        C = Bf.T @ Bf
        n = np.diag(C).copy()
        if measure == 'cosine':
            S = C / np.sqrt(np.maximum(np.outer(n, n), 1e-9))
        elif measure == 'jaccard':
            S = C / np.maximum(n[:, None] + n[None, :] - C, 1e-9)
        else:  # lift = (c/m) / ((|Ui|/m)(|Uj|/m))
            S = C * ds.nu / np.maximum(np.outer(n, n), 1e-9)
        S[C < min_support] = 0
        np.fill_diagonal(S, 0)
        return S.astype(np.float32)
    return env.cache(f'cooc_{measure}_{min_support}', build)


def cooc(measure):
    def run(ctx, env, p):
        """score(u,i) = Σ_{j∈I_u} s(i,j)."""
        if ctx.n == 0:
            return Out(scores=np.full(env.ds.ni, np.nan), info={'fallback': 'historique vide'})
        S = cooccurrence(env, measure, p['min_support'])
        s = S[:, ctx.items].sum(1)
        return Out(scores=np.where(s > 0, s, np.nan))
    return run


def similar_by_cooc(env, item, k, measure='cosine', min_support=2):
    S = cooccurrence(env, measure, min_support)[item]
    idx = np.argsort(-S)[:k]
    return [(int(i), float(S[i])) for i in idx if S[i] > 0]

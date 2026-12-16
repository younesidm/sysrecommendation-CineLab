"""Chapter 5 — matrix factorisation (explicit SGD/ALS, classical SVD, implicit ALS)."""
import time

import numpy as np

from ..core import Out


class _UserCache:
    """Use the trained user vector when the history is unchanged, otherwise fold the user in."""

    def remember(self, ds):
        self.user_ids = dict(ds.uindex)
        self.n_train = {u: int(n) for u, n in zip(ds.users, np.bincount(ds.u, minlength=ds.nu))}

    def known(self, ctx):
        k = self.user_ids.get(ctx.key)
        return k if k is not None and self.n_train.get(ctx.key) == ctx.n else None


class BiasedMF(_UserCache):
    """r̂ = μ + b_u + b_i + p_uᵀq_i, L = ½Σ[e² + λf(‖p‖²+‖q‖²) + λb(b_u²+b_i²)] (per-observation penalty)."""

    def __init__(self, k=32, method='sgd', epochs=25, lr=0.01, reg_f=0.05, reg_b=0.02, iters=12, seed=0):
        self.k, self.method, self.epochs, self.lr, self.reg_f, self.reg_b, self.iters, self.seed = k, method, epochs, lr, reg_f, reg_b, iters, seed
        self.curve = []

    def fit(self, ds, log=lambda *_: None):
        rng = np.random.default_rng(self.seed)
        m = ds.explicit
        u, i, r = ds.u[m], ds.i[m], ds.r[m]
        val = rng.random(len(r)) < 0.05
        tu, ti, tr = u[~val], i[~val], r[~val]
        self.mu = float(tr.mean())
        self.bu, self.bi = np.zeros(ds.nu), np.zeros(ds.ni)
        self.P = rng.normal(0, 0.1, (ds.nu, self.k)) if self.k else np.zeros((ds.nu, 0))
        self.Q = rng.normal(0, 0.1, (ds.ni, self.k)) if self.k else np.zeros((ds.ni, 0))
        best, best_state = np.inf, None
        rounds = self.epochs if self.method == 'sgd' else self.iters
        for epoch in range(rounds):
            if self.method == 'sgd':
                self._sgd_epoch(rng, tu, ti, tr)
            else:
                self._als_round(ds, tu, ti, tr)
            train_rmse = self._rmse(tu, ti, tr)
            val_rmse = self._rmse(u[val], i[val], r[val])
            self.curve.append({'epoch': epoch + 1, 'train_rmse': round(train_rmse, 4), 'val_rmse': round(val_rmse, 4)})
            log(f'{self.method.upper()} époque {epoch + 1}/{rounds} — RMSE validation {val_rmse:.4f}')
            if val_rmse < best:
                best, best_state = val_rmse, (self.bu.copy(), self.bi.copy(), self.P.copy(), self.Q.copy())
        self.bu, self.bi, self.P, self.Q = best_state
        self.best_val_rmse = round(best, 4)
        self.remember(ds)
        self.item_known = ds.item_rating_count > 0
        return self

    def _rmse(self, u, i, r):
        pred = self.mu + self.bu[u] + self.bi[i] + np.einsum('ij,ij->i', self.P[u], self.Q[i])
        return float(np.sqrt(np.mean((r - pred) ** 2)))

    def _sgd_epoch(self, rng, u, i, r):
        P, Q, bu, bi, mu = self.P, self.Q, self.bu, self.bi, self.mu
        lr, lf, lb = self.lr, self.reg_f, self.reg_b
        for idx in rng.permutation(len(r)):
            uu, ii = u[idx], i[idx]
            p_old, q_old = P[uu].copy(), Q[ii].copy()
            e = r[idx] - (mu + bu[uu] + bi[ii] + p_old @ q_old)
            bu[uu] += lr * (e - lb * bu[uu])
            bi[ii] += lr * (e - lb * bi[ii])
            P[uu] += lr * (e * q_old - lf * p_old)
            Q[ii] += lr * (e * p_old - lf * q_old)

    def _solve_block(self, F, y):
        """(XᵀX + D) z = Xᵀy with X = [1 ; f], D = n·diag(λb, λf…), solved as augmented least squares."""
        n = len(y)
        X = np.hstack([np.ones((n, 1)), F])
        D = np.sqrt(n * np.array([self.reg_b] + [self.reg_f] * F.shape[1]))
        z = np.linalg.lstsq(np.vstack([X, np.diag(D)]), np.concatenate([y, np.zeros(len(D))]), rcond=None)[0]
        return z[0], z[1:]

    def _als_round(self, ds, u, i, r):
        by_user = np.argsort(u, kind='stable')
        for uu, rows in _groups(u, by_user):
            self.bu[uu], self.P[uu] = self._solve_block(self.Q[i[rows]], r[rows] - self.mu - self.bi[i[rows]])
        by_item = np.argsort(i, kind='stable')
        for ii, rows in _groups(i, by_item):
            self.bi[ii], self.Q[ii] = self._solve_block(self.P[u[rows]], r[rows] - self.mu - self.bu[u[rows]])

    def user_vector(self, ctx):
        k = self.known(ctx)
        if k is not None:
            return self.bu[k], self.P[k], 'entraîné'
        m = ~np.isnan(ctx.ratings)
        if not m.any():
            return 0.0, np.zeros(self.Q.shape[1]), 'nouvel utilisateur (biais nul)'
        J = ctx.items[m]
        bu, pu = self._solve_block(self.Q[J], ctx.ratings[m] - self.mu - self.bi[J])
        return bu, pu, 'fold-in (moindres carrés, Q fixé)'

    def predict_all(self, ctx):
        bu, pu, how = self.user_vector(ctx)
        return self.mu + bu + self.bi + self.Q @ pu, how

    def scores(self, ctx, env, p):
        pred, how = self.predict_all(ctx)
        return Out(scores=np.where(self.item_known, np.clip(pred, 0.5, 5.0), np.nan), info={'user_vector': how})

    def predict(self, ctx, items):
        return np.clip(self.predict_all(ctx)[0][items], 0.5, 5.0)


class ImputedSVD(_UserCache):
    """Classical truncated SVD: needs a complete matrix → impute missing residuals with 0 (user mean)."""

    def __init__(self, k=20):
        self.k, self.curve = k, []

    def fit(self, ds, log=lambda *_: None):
        from scipy.sparse.linalg import svds
        Z = (ds.R - ds.user_mean[:, None]) * ds.O
        U, s, Vt = svds(Z.astype(np.float64), k=self.k)
        self.V = Vt.T
        self.user_mean = ds.user_mean.copy()
        self.mu = ds.mu
        self.singular_values = np.sort(s)[::-1].round(2).tolist()
        self.remember(ds)
        self.item_known = ds.item_rating_count > 0
        log(f'SVD tronquée rang {self.k}')
        return self

    def predict_all(self, ctx):
        m = ~np.isnan(ctx.ratings)
        mu_u = float(ctx.ratings[m].mean()) if m.any() else self.mu
        z = np.zeros(self.V.shape[0])
        z[ctx.items[m]] = ctx.ratings[m] - mu_u
        return mu_u + self.V @ (self.V.T @ z)

    def scores(self, ctx, env, p):
        return Out(scores=np.where(self.item_known, np.clip(self.predict_all(ctx), 0.5, 5.0), np.nan))

    def predict(self, ctx, items):
        return np.clip(self.predict_all(ctx)[items], 0.5, 5.0)


class ImplicitALS(_UserCache):
    """z = 1[a>0], c = 1 + αa ; (QᵀQ + Qᵀ(C_u−I)Q + λI) p_u = QᵀC_u z_u."""

    def __init__(self, k=32, alpha=10.0, reg=0.1, iters=12, seed=0):
        self.k, self.alpha, self.reg, self.iters, self.seed = k, alpha, reg, iters, seed
        self.curve = []

    def fit(self, ds, log=lambda *_: None):
        rng = np.random.default_rng(self.seed)
        A = ds.A
        self.P = rng.normal(0, 0.01, (ds.nu, self.k))
        self.Q = rng.normal(0, 0.01, (ds.ni, self.k))
        rows = [np.flatnonzero(A[u]) for u in range(ds.nu)]
        cols = [np.flatnonzero(A[:, i]) for i in range(ds.ni)]
        for it in range(self.iters):
            t0 = time.time()
            self._half(self.P, self.Q, rows, lambda u, idx: A[u, idx])
            self._half(self.Q, self.P, cols, lambda i, idx: A[idx, i])
            loss = self._loss(A)
            self.curve.append({'epoch': it + 1, 'loss': round(loss, 2)})
            log(f'ALS implicite itération {it + 1}/{self.iters} ({time.time() - t0:.1f}s)')
        self.remember(ds)
        self.item_known = ds.item_count > 0
        return self

    def _half(self, X, Y, lists, counts):
        YtY = Y.T @ Y
        I = self.reg * np.eye(self.k)
        for row, idx in enumerate(lists):
            if len(idx) == 0:
                X[row] = 0
                continue
            Yi, c = Y[idx], 1 + self.alpha * counts(row, idx)
            X[row] = np.linalg.solve(YtY + (Yi.T * (c - 1)) @ Yi + I, (Yi.T * c).sum(1))

    def _loss(self, A):
        S = self.P @ self.Q.T
        C = 1 + self.alpha * A
        return float((C * ((A > 0) - S) ** 2).sum() + self.reg * ((self.P ** 2).sum() + (self.Q ** 2).sum()))

    def user_vector(self, ctx):
        k = self.known(ctx)
        if k is not None:
            return self.P[k], 'entraîné'
        if ctx.n == 0:
            return np.zeros(self.k), 'nouvel utilisateur'
        Yi, c = self.Q[ctx.items], 1 + self.alpha * np.maximum(ctx.counts, 1)
        A = self.Q.T @ self.Q + (Yi.T * (c - 1)) @ Yi + self.reg * np.eye(self.k)
        return np.linalg.solve(A, (Yi.T * c).sum(1)), 'fold-in (un bloc ALS, Q fixé)'

    def scores(self, ctx, env, p):
        pu, how = self.user_vector(ctx)
        return Out(scores=np.where(self.item_known, self.Q @ pu, np.nan), info={'user_vector': how})


def _groups(keys, order):
    sorted_keys = keys[order]
    bounds = np.flatnonzero(np.diff(sorted_keys)) + 1
    for rows in np.split(order, bounds):
        if len(rows):
            yield int(keys[rows[0]]), rows


def explain_latent(model, ctx, env, item):
    """The liked item closest to the recommended one in the latent space."""
    Q = model.Q
    m = ctx.pos_mask
    J = ctx.items[m]
    if len(J) == 0 or Q.shape[1] == 0:
        return None
    qn = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-9)
    j = int(J[int(np.argmax(qn[J] @ qn[item]))])
    return f"Facteurs latents proches de « {env.ds.catalog.items[j]['title']} »"

"""Chapter 6 — learning to rank: BPR-MF, WARP, pointwise / pairwise / listwise rankers, LambdaMART."""
import warnings

import numpy as np

from ..core import LIKE, Out

warnings.filterwarnings('ignore', message='X does not have valid feature names')
from .components import FEATURES, candidates, feature_matrix
from .factorization import _UserCache


class PairwiseMF(_UserCache):
    """s_ui = b_i + p_uᵀq_i trained with BPR (logistic on Δ) or WARP (hinge weighted by L(r̃))."""

    def __init__(self, loss='bpr', k=32, epochs=20, lr=0.05, reg=0.01, max_trials=100, seed=0):
        self.loss, self.k, self.epochs, self.lr, self.reg, self.max_trials, self.seed = loss, k, epochs, lr, reg, max_trials, seed
        self.curve = []

    def fit(self, ds, log=lambda *_: None):
        rng = np.random.default_rng(self.seed)
        Pm = ds.P
        self.P = rng.normal(0, 0.1, (ds.nu, self.k))
        self.Q = rng.normal(0, 0.1, (ds.ni, self.k))
        self.b = np.zeros(ds.ni)
        pu, pi = np.nonzero(Pm)
        n_pos = Pm.sum(1)
        for epoch in range(self.epochs):
            total, used = 0.0, 0
            for idx in rng.integers(0, len(pu), len(pu)):
                u, i = pu[idx], pi[idx]
                if self.loss == 'bpr':
                    j = self._negative(rng, Pm[u])
                    total += self._bpr_step(u, i, j)
                    used += 1
                else:
                    step = self._warp_step(rng, Pm[u], u, i, ds.ni - n_pos[u])
                    total += step
                    used += step > 0
            auc = self._sample_auc(rng, Pm, pu, pi)
            self.curve.append({'epoch': epoch + 1, 'loss': round(total / max(len(pu), 1), 4), 'auc': round(auc, 4)})
            log(f'{self.loss.upper()} époque {epoch + 1}/{self.epochs} — AUC échantillonnée {auc:.3f}')
        self.remember(ds)
        self.item_known = ds.item_count > 0
        return self

    @staticmethod
    def _negative(rng, positives):
        while True:
            j = int(rng.integers(len(positives)))
            if not positives[j]:
                return j

    def _bpr_step(self, u, i, j):
        p_old, qi_old, qj_old = self.P[u].copy(), self.Q[i].copy(), self.Q[j].copy()
        delta = self.b[i] - self.b[j] + p_old @ (qi_old - qj_old)
        g = np.exp(-np.logaddexp(0, delta))  # σ(−Δ)
        lr, reg = self.lr, self.reg
        self.P[u] += lr * (g * (qi_old - qj_old) - reg * p_old)
        self.Q[i] += lr * (g * p_old - reg * qi_old)
        self.Q[j] += lr * (-g * p_old - reg * qj_old)
        self.b[i] += lr * (g - reg * self.b[i])
        self.b[j] += lr * (-g - reg * self.b[j])
        return float(np.logaddexp(0, -delta))

    def _warp_step(self, rng, positives, u, i, M):
        """Draw contrasts until 1 + s_uj > s_ui; r̃ ≈ ⌊M/T⌋, L(r̃) = Σ_{t≤r̃} 1/t weights the hinge gradient."""
        s_i = self.b[i] + self.P[u] @ self.Q[i]
        draws = rng.integers(0, len(positives), self.max_trials)
        draws = draws[~positives[draws]]
        if len(draws) == 0:
            return 0.0
        s_j = self.b[draws] + self.Q[draws] @ self.P[u]
        viol = np.flatnonzero(1 + s_j > s_i)
        if len(viol) == 0:
            return 0.0
        T, j = int(viol[0]) + 1, int(draws[viol[0]])
        r = int(np.clip(M // T, 1, M))
        L = float(np.sum(1.0 / np.arange(1, r + 1)))
        p_old, qi_old, qj_old = self.P[u].copy(), self.Q[i].copy(), self.Q[j].copy()
        lr, reg = self.lr, self.reg
        self.P[u] += lr * (L * (qi_old - qj_old) - reg * p_old)
        self.Q[i] += lr * (L * p_old - reg * qi_old)
        self.Q[j] += lr * (-L * p_old - reg * qj_old)
        self.b[i] += lr * (L - reg * self.b[i])
        self.b[j] += lr * (-L - reg * self.b[j])
        return L

    def _sample_auc(self, rng, Pm, pu, pi, n=3000):
        idx = rng.integers(0, len(pu), n)
        j = rng.integers(0, Pm.shape[1], n)
        keep = ~Pm[pu[idx], j]
        u, i, j = pu[idx][keep], pi[idx][keep], j[keep]
        si = self.b[i] + np.einsum('ij,ij->i', self.P[u], self.Q[i])
        sj = self.b[j] + np.einsum('ij,ij->i', self.P[u], self.Q[j])
        return float(np.mean(si > sj))

    def user_vector(self, ctx):
        k = self.known(ctx)
        if k is not None:
            return self.P[k], 'entraîné'
        pos = ctx.items[ctx.pos_mask]
        if len(pos) == 0:
            return np.zeros(self.k), 'nouvel utilisateur (biais d’items seuls)'
        rng = np.random.default_rng(0)
        p = self.Q[pos].mean(0)
        positives = np.zeros(len(self.b), dtype=bool)
        positives[pos] = True
        for _ in range(300):  # BPR steps on p_u only, item parameters fixed
            i, j = int(pos[rng.integers(len(pos))]), self._negative(rng, positives)
            d = self.Q[i] - self.Q[j]
            g = np.exp(-np.logaddexp(0, self.b[i] - self.b[j] + p @ d))
            p += 0.05 * (g * d - self.reg * p)
        return p, 'fold-in (pas BPR sur p_u, items fixés)'

    def scores(self, ctx, env, p):
        pu, how = self.user_vector(ctx)
        return Out(scores=np.where(self.item_known, self.b + self.Q @ pu, np.nan), info={'user_vector': how})


# ---------------- Feature-based rankers trained on a held-out period ----------------

def grade(rating):
    return 2 if rating >= 4.5 else (1 if rating >= LIKE else 0)


def build_groups(env, users, labels_of):
    """One group per user: candidates, features, graded labels. Users without any relevant candidate are skipped."""
    from ..core import make_ctx
    groups = []
    for key in users:
        labels = labels_of(key)
        if not any(g > 0 for g in labels.values()):
            continue
        ctx = make_ctx(env.ds, key)
        cand, _ = candidates(ctx, env)
        if len(cand) == 0:
            continue
        y = np.array([labels.get(int(i), 0) for i in cand])
        if y.max() == 0:
            continue
        groups.append((feature_matrix(ctx, env, cand), y))
    return groups


class Rankers:
    """Pointwise (BCE), pairwise (logistic on differences), ListNet, LambdaMART and non-negative stacking."""

    def fit(self, groups, log=lambda *_: None):
        from lightgbm import LGBMRanker
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        X = np.vstack([g[0] for g in groups])
        y = np.concatenate([g[1] for g in groups])
        sizes = [len(g[1]) for g in groups]
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        self.info = {'groups': len(groups), 'rows': int(len(y)), 'positives': int((y > 0).sum()), 'features': FEATURES}
        log('Pointwise : régression logistique')
        self.pointwise = LogisticRegression(max_iter=3000).fit(Xs, (y > 0).astype(int))
        log('Pairwise : logistique sur les différences de caractéristiques')
        rng = np.random.default_rng(0)
        diffs, start = [], 0
        for n in sizes:
            gx, gy = Xs[start:start + n], y[start:start + n]
            pos, neg = np.flatnonzero(gy > 0), np.flatnonzero(gy == 0)
            for i in pos:
                if len(neg):
                    for j in rng.choice(neg, min(20, len(neg)), replace=False):
                        diffs.append(gx[i] - gx[j])
            start += n
        D = np.array(diffs)
        self.pairwise = LogisticRegression(fit_intercept=False, max_iter=3000).fit(np.vstack([D, -D]), np.r_[np.ones(len(D)), np.zeros(len(D))])
        log('Listwise : ListNet top-one')
        self.listnet_w, self.listnet_curve = self._listnet(Xs, y, sizes)
        log('LambdaMART : arbres boostés, objectif lambdarank')
        self.lambdamart = LGBMRanker(objective='lambdarank', n_estimators=250, learning_rate=0.05, num_leaves=31,
                                     min_child_samples=20, verbose=-1).fit(X, y, group=sizes)
        self.importance = dict(zip(FEATURES, self.lambdamart.booster_.feature_importance('gain').round(1).tolist()))
        log('Stacking : combinaison linéaire à poids positifs')
        self.stack_cols = [FEATURES.index(c) for c in ('content', 'embedding', 'item_knn', 'ials', 'log_popularity')]
        self.stack_w, self.stack_b = self._nonneg_logistic(Xs[:, self.stack_cols], (y > 0).astype(float))
        return self

    @staticmethod
    def _listnet(Xs, y, sizes, epochs=300, lr=0.5, reg=1e-3):
        """ℓ = −Σ P_y(i) log P_s(i) with P = softmax over the list; ∂ℓ/∂s = P_s − P_y."""
        w, curve, bounds = np.zeros(Xs.shape[1]), [], np.cumsum([0] + sizes)
        for epoch in range(epochs):
            grad, loss = reg * w, 0.0
            for a, b in zip(bounds[:-1], bounds[1:]):
                s = Xs[a:b] @ w
                ps = np.exp(s - s.max()); ps /= ps.sum()
                py = np.exp(y[a:b] - y[a:b].max()); py /= py.sum()
                grad += Xs[a:b].T @ (ps - py) / len(sizes)
                loss -= float(py @ np.log(ps + 1e-12)) / len(sizes)
            w -= lr * grad
            if epoch % 20 == 0 or epoch == epochs - 1:
                curve.append({'epoch': epoch + 1, 'loss': round(loss, 4)})
        return w, curve

    @staticmethod
    def _nonneg_logistic(X, y, epochs=2000, lr=0.1):
        w, b = np.zeros(X.shape[1]), 0.0
        for _ in range(epochs):
            p = 1 / (1 + np.exp(-(X @ w + b)))
            w = np.maximum(0, w - lr * X.T @ (p - y) / len(y))
            b -= lr * float(np.mean(p - y))
        return w, b

    def score(self, method, X):
        Xs = self.scaler.transform(X)
        if method == 'pointwise':
            return self.pointwise.decision_function(Xs)
        if method == 'pairwise':
            return Xs @ self.pairwise.coef_.ravel()
        if method == 'listnet':
            return Xs @ self.listnet_w
        if method == 'stacking':
            return Xs[:, self.stack_cols] @ self.stack_w + self.stack_b
        return self.lambdamart.predict(X)

    def weights(self, method):
        if method == 'pointwise':
            return dict(zip(FEATURES, self.pointwise.coef_.ravel().round(3).tolist()))
        if method == 'pairwise':
            return dict(zip(FEATURES, self.pairwise.coef_.ravel().round(3).tolist()))
        if method == 'listnet':
            return dict(zip(FEATURES, self.listnet_w.round(3).tolist()))
        if method == 'stacking':
            return dict(zip([FEATURES[c] for c in self.stack_cols], self.stack_w.round(3).tolist()))
        return self.importance


def rerank(method):
    def run(ctx, env, p):
        rankers = env.models.get('rankers')
        cand, pools = candidates(ctx, env)
        if len(cand) == 0:
            return Out(ranked=[], info={'candidates': 0})
        s = rankers.score(method, feature_matrix(ctx, env, cand))
        order = np.argsort(-s, kind='stable')
        return Out(ranked=[int(cand[o]) for o in order], rank_scores=[float(s[o]) for o in order],
                   info={'candidates': int(len(cand)), 'pools': pools})
    return run

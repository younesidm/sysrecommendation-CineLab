"""Chapter 2 — baselines, recency and multi-armed bandits."""
import math

import numpy as np

from ..core import DAY, LIKE, Out


def popularity(ctx, env, p):
    """Number of distinct users who interacted with the item."""
    return Out(scores=env.ds.item_count.copy())


def mean_rating(ctx, env, p):
    s = env.ds.item_mean.copy()
    s[env.ds.item_rating_count < p['n_min']] = np.nan
    return Out(scores=s)


def bayes_mean(ctx, env, p):
    """s(i) = (n_i r̄_i + m μ0) / (n_i + m)."""
    ds, m = env.ds, p['m']
    n, mean = ds.item_rating_count, np.nan_to_num(ds.item_mean)
    return Out(scores=(n * mean + m * ds.mu) / (n + m), info={'mu0': round(ds.mu, 3)})


def liked_rate(ctx, env, p):
    """Beta–Bernoulli smoothing: p̃ = (c + m p0) / (n + m), success = rating ≥ 4."""
    ds, m = env.ds, p['m']
    likes = (ds.O & (ds.R >= LIKE)).sum(0).astype(float)
    n = ds.item_rating_count
    p0 = likes.sum() / max(n.sum(), 1)
    return Out(scores=(likes + m * p0) / (n + m), info={'p0': round(float(p0), 3)})


def _event_ages(env):
    return (env.ds.now - env.ds.t) / DAY


def window(ctx, env, p):
    """popW(i,t) = Σ 1[t − W ≤ t_e < t]."""
    age = _event_ages(env)
    keep = (age >= 0) & (age < p['days'])
    return Out(scores=np.bincount(env.ds.i[keep], minlength=env.ds.ni).astype(float))


def decay(ctx, env, p):
    """poph(i,t) = Σ 2^(−(t − t_e)/h)."""
    age = np.clip(_event_ages(env), 0, None)
    return Out(scores=np.bincount(env.ds.i, weights=2.0 ** (-age / p['half_life']), minlength=env.ds.ni))


def acceleration(ctx, env, p):
    """(c_recent + 1) / (c_previous + 1) for two consecutive windows; needs a minimum recent volume."""
    age, w = _event_ages(env), p['days']
    recent = np.bincount(env.ds.i[(age >= 0) & (age < w)], minlength=env.ds.ni).astype(float)
    before = np.bincount(env.ds.i[(age >= w) & (age < 2 * w)], minlength=env.ds.ni).astype(float)
    s = (recent + 1) / (before + 1)
    s[recent < p['min_recent']] = np.nan
    return Out(scores=s)


# ---------------- Bandits (live exploration row + offline simulation) ----------------

class BanditArms:
    """Shared arm statistics, one set per policy so that the three policies are compared fairly."""
    POLICIES = ('epsilon_greedy', 'ucb1', 'thompson')

    def __init__(self, arms):
        self.arms = list(arms)
        self.pos = {a: k for k, a in enumerate(self.arms)}
        self.N = {pol: np.zeros(len(self.arms)) for pol in self.POLICIES}
        self.S = {pol: np.zeros(len(self.arms)) for pol in self.POLICIES}
        self.t = {pol: 0 for pol in self.POLICIES}

    def update(self, policy, item, reward):
        k = self.pos.get(item)
        if k is None or policy not in self.N:
            return
        self.N[policy][k] += 1
        self.S[policy][k] += reward

    def round(self, policy):
        if policy in self.t:
            self.t[policy] += 1

    def stats(self, policy, epsilon=0.1, alpha0=1.0, beta0=1.0):
        N, S, t = self.N[policy], self.S[policy], max(self.t[policy], 1)
        Q = np.divide(S, N, out=np.zeros_like(S), where=N > 0)
        ucb = np.where(N > 0, Q + np.sqrt(2 * math.log(max(t, 2)) / np.maximum(N, 1)), np.inf)
        return {'N': N, 'S': S, 'Q': Q, 'ucb': ucb, 'alpha': alpha0 + S, 'beta': beta0 + N - S, 't': t}

    def select(self, policy, k, rng, epsilon=0.1, alpha0=1.0, beta0=1.0):
        """Slate of k arms. Each slot applies the policy among the arms not yet placed."""
        st = self.stats(policy, epsilon, alpha0, beta0)
        if policy == 'thompson':
            theta = rng.beta(st['alpha'], st['beta'])
            order = np.lexsort((rng.random(len(theta)), -theta))
            return [self.arms[j] for j in order[:k]], theta[order[:k]].tolist()
        if policy == 'ucb1':
            index = st['ucb'] + rng.random(len(self.arms)) * 1e-9  # untested arms first, random tie-break
            order = np.argsort(-index)
            return [self.arms[j] for j in order[:k]], [float(min(index[j], 99)) for j in order[:k]]
        left, slate, values = list(range(len(self.arms))), [], []
        for _ in range(min(k, len(left))):
            if rng.random() < epsilon:
                j = left[rng.integers(len(left))]
            else:
                best = max(st['Q'][x] for x in left)
                ties = [x for x in left if st['Q'][x] == best]
                j = ties[rng.integers(len(ties))]
            left.remove(j)
            slate.append(self.arms[j])
            values.append(float(st['Q'][j]))
        return slate, values


def simulate(true_p, horizon, runs, epsilon, seed=0):
    """Cumulative pseudo-regret Σ (p* − p_At) of greedy, ε-greedy, UCB1 and Thompson on the same arms."""
    rng = np.random.default_rng(seed)
    J, best = len(true_p), max(true_p)
    curves = {name: np.zeros(horizon) for name in ('greedy', 'epsilon_greedy', 'ucb1', 'thompson')}
    picks = {name: np.zeros(J) for name in curves}
    for _ in range(runs):
        rewards = rng.random((horizon, J)) < true_p  # common random numbers across policies
        for name in curves:
            N, S, regret = np.zeros(J), np.zeros(J), 0.0
            alpha, beta = np.ones(J), np.ones(J)
            for t in range(horizon):
                if name == 'thompson':
                    a = int(np.argmax(rng.beta(alpha, beta)))
                elif name == 'ucb1':
                    a = t if t < J else int(np.argmax(S / N + np.sqrt(2 * math.log(t + 1) / N)))
                else:
                    explore = name == 'epsilon_greedy' and rng.random() < epsilon
                    if t < J:
                        a = t
                    elif explore:
                        a = int(rng.integers(J))
                    else:
                        Q = S / np.maximum(N, 1)
                        ties = np.flatnonzero(Q == Q.max())
                        a = int(ties[rng.integers(len(ties))])
                r = float(rewards[t, a])
                N[a] += 1
                S[a] += r
                alpha[a] += r
                beta[a] += 1 - r
                regret += best - true_p[a]
                curves[name][t] += regret
            picks[name] += N
    step = max(1, horizon // 200)
    return {name: {'regret': (c[::step] / runs).round(3).tolist(), 'pulls': (picks[name] / runs).round(1).tolist()}
            for name, c in curves.items()} | {'t': list(range(1, horizon + 1, step))}

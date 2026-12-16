"""Chapters 8–10 (simplified versions — the course only publishes their outline):
NeuMF (NCF), Two-Tower retrieval, Markov chain, SASRec-style Transformer, LightGCN."""
import os
import warnings

import numpy as np

from ..core import Out
from .factorization import _UserCache

warnings.filterwarnings('ignore', message='enable_nested_tensor')


def _torch():
    import torch
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    torch.manual_seed(0)
    return torch


def _sequences(ds):
    order = np.lexsort((ds.t, ds.u))
    users, items = ds.u[order], ds.i[order]
    bounds = np.flatnonzero(np.diff(users)) + 1
    return {int(users[s[0]]): items[s] for s in np.split(np.arange(len(users)), bounds) if len(s)}


# ---------------- Chapter 8: NeuMF ----------------

class NeuMF(_UserCache):
    """ŷ = σ(hᵀ[GMF(p_u ⊙ q_i) ; MLP([p'_u ; q'_i])]), BCE with sampled negatives."""

    def __init__(self, dim=16, mlp=(64, 32, 16), negatives=4, epochs=8, lr=2e-3, batch=1024):
        self.dim, self.mlp, self.negatives, self.epochs, self.lr, self.batch = dim, mlp, negatives, epochs, lr, batch
        self.curve = []

    def _net(self, nu, ni):
        torch = _torch()
        nn = torch.nn

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.ug, s.ig = nn.Embedding(nu, self.dim), nn.Embedding(ni, self.dim)
                s.um, s.im = nn.Embedding(nu, self.mlp[0] // 2), nn.Embedding(ni, self.mlp[0] // 2)
                layers = []
                for a, b in zip(self.mlp[:-1], self.mlp[1:]):
                    layers += [nn.Linear(a, b), nn.ReLU()]
                s.tower = nn.Sequential(*layers)
                s.out = nn.Linear(self.dim + self.mlp[-1], 1)
                for e in (s.ug, s.ig, s.um, s.im):
                    nn.init.normal_(e.weight, std=0.01)

            def forward(s, u_g, u_m, items):
                gmf = u_g * s.ig(items)
                mlp = s.tower(torch.cat([u_m, s.im(items)], -1))
                return s.out(torch.cat([gmf, mlp], -1)).squeeze(-1)
        return Net()

    def fit(self, ds, log=lambda *_: None):
        torch = _torch()
        rng = np.random.default_rng(0)
        self.net = self._net(ds.nu, ds.ni)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        pu, pi = np.nonzero(ds.P)
        for epoch in range(self.epochs):
            u = np.repeat(pu, 1 + self.negatives)
            i = np.concatenate([pi[:, None], rng.integers(0, ds.ni, (len(pi), self.negatives))], 1).ravel()
            y = np.tile(np.r_[1.0, np.zeros(self.negatives)], len(pu))
            y[(y == 0) & ds.P[u, i]] = 1.0
            perm, total = rng.permutation(len(u)), 0.0
            for s in range(0, len(u), self.batch):
                b = perm[s:s + self.batch]
                ub, ib = torch.as_tensor(u[b]), torch.as_tensor(i[b])
                logit = self.net(self.net.ug(ub), self.net.um(ub), ib)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, torch.as_tensor(y[b], dtype=torch.float32))
                opt.zero_grad(); loss.backward(); opt.step()
                total += float(loss.detach()) * len(b)
            self.curve.append({'epoch': epoch + 1, 'loss': round(total / len(u), 4)})
            log(f'NeuMF époque {epoch + 1}/{self.epochs} — BCE {total / len(u):.4f}')
        self.net.eval()
        self.remember(ds)
        self.item_known = ds.item_count > 0
        return self

    def scores(self, ctx, env, p):
        torch = _torch()
        k = self.known(ctx)
        items = torch.arange(len(self.item_known))
        if k is not None:
            ug, um, how = self.net.ug.weight[k].detach(), self.net.um.weight[k].detach(), 'entraîné'
        else:
            ug, um, how = self._fold_in(ctx)
        with torch.no_grad():
            s = self.net(ug.expand(len(items), -1), um.expand(len(items), -1), items).numpy()
        return Out(scores=np.where(self.item_known, s, np.nan), info={'user_vector': how})

    def _fold_in(self, ctx):
        torch = _torch()
        pos = ctx.items[ctx.pos_mask]
        ug = torch.zeros(self.dim, requires_grad=True)
        um = torch.zeros(self.mlp[0] // 2, requires_grad=True)
        if len(pos) == 0:
            return ug.detach(), um.detach(), 'nouvel utilisateur'
        opt = torch.optim.Adam([ug, um], lr=0.05)
        rng = np.random.default_rng(0)
        for _ in range(60):
            neg = rng.integers(0, len(self.item_known), len(pos) * 4)
            items = torch.as_tensor(np.r_[pos, neg])
            y = torch.as_tensor(np.r_[np.ones(len(pos)), np.zeros(len(neg))], dtype=torch.float32)
            logit = self.net(ug.expand(len(items), -1), um.expand(len(items), -1), items)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, y) + 1e-3 * (ug.square().sum() + um.square().sum())
            opt.zero_grad(); loss.backward(); opt.step()
        return ug.detach(), um.detach(), 'fold-in (embeddings utilisateur optimisés, réseau fixé)'


# ---------------- Chapter 8: Two-Tower ----------------

class TwoTower:
    """Item tower: [embedding sémantique ; genres ; id]. User tower: moyennes de l'historique — pas d'id utilisateur,
    donc un nouveau profil est encodé directement. Perte softmax sur les exemples du batch (in-batch negatives)."""

    def __init__(self, dim=64, epochs=12, lr=2e-3, batch=512, temperature=0.1):
        self.dim, self.epochs, self.lr, self.batch, self.temperature = dim, epochs, lr, batch, temperature
        self.curve = []

    def fit(self, ds, feats, log=lambda *_: None):
        torch = _torch()
        nn = torch.nn
        E = torch.as_tensor(feats.E)
        G = torch.as_tensor(ds.catalog.G)
        d_in = E.shape[1] + G.shape[1]
        ni, dim = ds.ni, self.dim

        class Towers(nn.Module):
            def __init__(s):
                super().__init__()
                s.id = nn.Embedding(ni, 32)
                nn.init.normal_(s.id.weight, std=0.01)
                s.item = nn.Sequential(nn.Linear(d_in + 32, 128), nn.ReLU(), nn.Linear(128, dim))
                s.user = nn.Sequential(nn.Linear(d_in + 32, 128), nn.ReLU(), nn.Linear(128, dim))

            def item_features(s, idx):
                return torch.cat([E[idx], G[idx], s.id(idx)], -1)

            def items(s, idx):
                return nn.functional.normalize(s.item(s.item_features(idx)), dim=-1)

            def users(s, hist_sum, counts):
                return nn.functional.normalize(s.user(hist_sum / counts.clamp(min=1)[:, None]), dim=-1)
        self.net = Towers()
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        rng = np.random.default_rng(0)
        pu, pi = np.nonzero(ds.P)
        n_pos = np.bincount(pu, minlength=ds.nu)
        Pt = torch.as_tensor(ds.P, dtype=torch.float32)
        for epoch in range(self.epochs):
            perm, total = rng.permutation(len(pu)), 0.0
            for s in range(0, len(pu), self.batch):
                b = perm[s:s + self.batch]
                ub, ib = torch.as_tensor(pu[b]), torch.as_tensor(pi[b])
                feats_all = self.net.item_features(torch.arange(ni))
                hist = Pt[ub] @ feats_all - self.net.item_features(ib)  # leave the target out of the user history
                users = self.net.users(hist, torch.as_tensor(n_pos[pu[b]] - 1, dtype=torch.float32))
                logits = users @ self.net.items(ib).T / self.temperature
                loss = nn.functional.cross_entropy(logits, torch.arange(len(b)))
                opt.zero_grad(); loss.backward(); opt.step()
                total += float(loss.detach()) * len(b)
            self.curve.append({'epoch': epoch + 1, 'loss': round(total / len(pu), 4)})
            log(f'Two-Tower époque {epoch + 1}/{self.epochs} — softmax in-batch {total / len(pu):.4f}')
        self.net.eval()
        with torch.no_grad():
            self.item_vectors = self.net.items(torch.arange(ni)).numpy()
            self.item_inputs = self.net.item_features(torch.arange(ni)).numpy()
        return self

    def scores(self, ctx, env, p):
        torch = _torch()
        pos = ctx.items[ctx.pos_mask]
        if len(pos) == 0:
            return Out(scores=np.full(len(self.item_vectors), np.nan), info={'fallback': 'historique vide'})
        with torch.no_grad():
            u = self.net.users(torch.as_tensor(self.item_inputs[pos].sum(0, keepdims=True)), torch.tensor([float(len(pos))])).numpy()[0]
        return Out(scores=self.item_vectors @ u, info={'user_vector': 'tour utilisateur (historique)'})


# ---------------- Chapter 9: sequential ----------------

class Markov:
    """P(i | j) from consecutive interactions; score = Σ_l 0.5^l · P(i | j_l) over the last items."""

    def fit(self, ds, log=lambda *_: None):
        from scipy import sparse
        rows, cols = [], []
        for seq in _sequences(ds).values():
            rows.extend(seq[:-1]); cols.extend(seq[1:])
        T = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(ds.ni, ds.ni))
        totals = np.asarray(T.sum(1)).ravel()
        self.T = sparse.diags(1 / np.maximum(totals, 1)) @ T
        self.transitions = len(rows)
        self.curve = []
        return self

    def scores(self, ctx, env, p):
        if ctx.n == 0:
            return Out(scores=np.full(self.T.shape[0], np.nan), info={'fallback': 'historique vide'})
        last = ctx.items[-p['order']:][::-1]
        s = np.zeros(self.T.shape[0])
        for l, j in enumerate(last):
            s += 0.5 ** l * self.T[j].toarray().ravel()
        return Out(scores=np.where(s > 0, s, np.nan), info={'last_items': [int(j) for j in last]})


class SASRec:
    """Causal self-attention over the last L items, next-item prediction (softmax over the catalogue)."""

    def __init__(self, dim=64, layers=2, heads=2, max_len=50, epochs=30, lr=1e-3, batch=64):
        self.dim, self.layers, self.heads, self.max_len, self.epochs, self.lr, self.batch = dim, layers, heads, max_len, epochs, lr, batch
        self.curve = []

    def fit(self, ds, log=lambda *_: None):
        torch = _torch()
        nn = torch.nn
        ni, L, dim = ds.ni, self.max_len, self.dim

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.items = nn.Embedding(ni + 1, dim, padding_idx=ni)
                s.pos = nn.Embedding(L, dim)
                layer = nn.TransformerEncoderLayer(dim, self.heads, dim * 2, dropout=0.2, batch_first=True, norm_first=True)
                s.encoder = nn.TransformerEncoder(layer, self.layers)
                s.norm = nn.LayerNorm(dim)

            def forward(s, seq):
                n = seq.shape[1]
                real = (seq != ni).unsqueeze(-1).float()
                h = (s.items(seq) * dim ** 0.5 + s.pos(torch.arange(n))) * real  # padded slots are zero vectors
                mask = torch.triu(torch.full((n, n), float('-inf')), 1)  # causal only: no fully-masked row, so no NaN
                h = s.encoder(h, mask=mask)
                return s.norm(h) @ s.items.weight[:ni].T
        self.net, self.ni = Net(), ni
        windows = []
        for seq in _sequences(ds).values():
            for end in range(len(seq), 1, -L):
                w = seq[max(0, end - L - 1):end]
                if len(w) >= 2:
                    windows.append(w)
        X = np.full((len(windows), L), ni)
        Y = np.full((len(windows), L), -100)
        for r, w in enumerate(windows):
            inp, tgt = w[:-1][-L:], w[1:][-L:]
            X[r, L - len(inp):], Y[r, L - len(tgt):] = inp, tgt
        X, Y = torch.as_tensor(X), torch.as_tensor(Y)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        rng = np.random.default_rng(0)
        for epoch in range(self.epochs):
            self.net.train()
            perm, total, count = rng.permutation(len(X)), 0.0, 0
            for s in range(0, len(X), self.batch):
                b = torch.as_tensor(perm[s:s + self.batch])
                logits = self.net(X[b])
                loss = nn.functional.cross_entropy(logits.reshape(-1, ni), Y[b].reshape(-1), ignore_index=-100)
                opt.zero_grad(); loss.backward(); opt.step()
                total += float(loss.detach()); count += 1
            self.curve.append({'epoch': epoch + 1, 'loss': round(total / count, 4)})
            if epoch % 5 == 4:
                log(f'SASRec époque {epoch + 1}/{self.epochs} — entropie croisée {total / count:.3f}')
        self.net.eval()
        return self

    def scores(self, ctx, env, p):
        torch = _torch()
        if ctx.n == 0:
            return Out(scores=np.full(self.ni, np.nan), info={'fallback': 'historique vide'})
        seq = ctx.items[-self.max_len:]
        x = torch.full((1, self.max_len), self.ni)
        x[0, self.max_len - len(seq):] = torch.as_tensor(seq)
        with torch.no_grad():
            s = self.net(x)[0, -1].numpy()
        return Out(scores=s, info={'sequence_length': int(len(seq))})


# ---------------- Chapter 10: LightGCN ----------------

class LightGCN(_UserCache):
    """e^(k+1) = D^{-1/2} A D^{-1/2} e^(k) on the user–item graph; final = mean of layers; BPR loss."""

    def __init__(self, dim=64, layers=3, epochs=40, lr=5e-3, reg=1e-4, batch=4096):
        self.dim, self.layers, self.epochs, self.lr, self.reg, self.batch = dim, layers, epochs, lr, reg, batch
        self.curve = []

    def fit(self, ds, log=lambda *_: None):
        torch = _torch()
        nu, ni = ds.nu, ds.ni
        pu, pi = np.nonzero(ds.P)
        rows = np.r_[pu, pi + nu]
        cols = np.r_[pi + nu, pu]
        deg = np.bincount(rows, minlength=nu + ni).astype(np.float32)
        vals = 1 / np.sqrt(deg[rows] * deg[cols])
        A = torch.sparse_coo_tensor(np.vstack([rows, cols]), vals, (nu + ni, nu + ni)).coalesce()
        emb = torch.nn.Parameter(torch.randn(nu + ni, self.dim) * 0.1)
        opt = torch.optim.Adam([emb], lr=self.lr)
        rng = np.random.default_rng(0)

        def propagate():
            layers, h = [emb], emb
            for _ in range(self.layers):
                h = torch.sparse.mm(A, h)
                layers.append(h)
            return torch.stack(layers).mean(0)
        for epoch in range(self.epochs):
            perm, total = rng.permutation(len(pu)), 0.0
            for s in range(0, len(pu), self.batch):
                b = perm[s:s + self.batch]
                u, i = pu[b], pi[b]
                j = rng.integers(0, ni, len(b))
                final = propagate()
                eu, ei, ej = final[u], final[nu + i], final[nu + torch.as_tensor(j)]
                loss = -torch.nn.functional.logsigmoid((eu * ei).sum(1) - (eu * ej).sum(1)).mean()
                loss = loss + self.reg * (emb[u].square().sum() + emb[nu + i].square().sum() + emb[nu + j].square().sum()) / len(b)
                opt.zero_grad(); loss.backward(); opt.step()
                total += float(loss.detach()) * len(b)
            self.curve.append({'epoch': epoch + 1, 'loss': round(total / len(pu), 4)})
            if epoch % 5 == 4:
                log(f'LightGCN époque {epoch + 1}/{self.epochs} — BPR {total / len(pu):.4f}')
        with torch.no_grad():
            final = propagate().numpy()
        self.U, self.I = final[:nu], final[nu:]
        self.remember(ds)
        self.item_known = ds.item_count > 0
        return self

    def scores(self, ctx, env, p):
        k = self.known(ctx)
        if k is not None:
            u, how = self.U[k], 'entraîné'
        else:
            pos = ctx.items[ctx.pos_mask]
            if len(pos) == 0:
                return Out(scores=np.full(len(self.I), np.nan), info={'fallback': 'historique vide'})
            u, how = self.I[pos].mean(0), 'moyenne des items voisins dans le graphe'
        return Out(scores=np.where(self.item_known, self.I @ u, np.nan), info={'user_vector': how})

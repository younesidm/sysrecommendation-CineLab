"""Runtime engine: live histories, dataset views, background training, bandits."""
import threading
import time
import traceback
from collections import defaultdict

import numpy as np

from .algos import registry
from .algos.baselines import BanditArms
from .algos.factorization import BiasedMF, ImplicitALS, ImputedSVD
from .algos.neural import LightGCN, Markov, NeuMF, SASRec, TwoTower
from .algos.ranking import PairwiseMF, Rankers, build_groups, grade
from .core import Catalog, Ctx, Dataset, load_movielens_ratings
from .features import Features

MODEL_SPECS = {
    'ials': ('ALS implicite', lambda: ImplicitALS()),
    'mf_sgd': ('Factorisation SGD', lambda: BiasedMF(method='sgd')),
    'bias': ('Biais seuls', lambda: BiasedMF(k=0, method='sgd', epochs=15)),
    'mf_als': ('Factorisation ALS', lambda: BiasedMF(method='als')),
    'svd': ('SVD tronquée', lambda: ImputedSVD()),
    'bpr': ('BPR-MF', lambda: PairwiseMF('bpr')),
    'warp': ('WARP', lambda: PairwiseMF('warp', lr=0.01, epochs=10)),
    'markov': ('Chaîne de Markov', lambda: Markov()),
    'ncf': ('NeuMF', lambda: NeuMF()),
    'two_tower': ('Two-Tower', lambda: TwoTower()),
    'sasrec': ('SASRec', lambda: SASRec()),
    'lightgcn': ('LightGCN', lambda: LightGCN()),
}
GENERATORS = ('ials', 'mf_sgd')  # component models needed by learning-to-rank and hybrids


class NotReady(Exception):
    pass


class ModelStore:
    def __init__(self):
        self.models, self.status = {}, {}

    def get(self, mid):
        m = self.models.get(mid)
        if m is None:
            state = self.status.get(mid, {}).get('state', 'en attente')
            raise NotReady(f'Modèle « {mid} » pas encore prêt ({state}).')
        return m

    def get_or_none(self, mid):
        return self.models.get(mid)


class Env:
    def __init__(self, ds, feats, models):
        self.ds, self.feats, self.models = ds, feats, models
        self._cache, self._lock = {}, threading.Lock()

    def cache(self, key, build):
        with self._lock:
            if key not in self._cache:
                self._cache[key] = build()
            return self._cache[key]


class Engine:
    def __init__(self, store, state_dir):
        self.store, self.state_dir = store, state_dir
        self.catalog = Catalog.load()
        self.catalog.apply_overrides(store.setting('title_overrides', {}))
        self.hidden = np.zeros(self.catalog.n, dtype=bool)
        self.set_hidden(store.setting('hidden_titles', []))
        self.algo_config = store.setting('algo_config', {})
        self.anchor = store.anchor()
        self.ml_records = load_movielens_ratings(self.catalog, self.anchor)
        self.log_lines, self.phase = [], 'Initialisation'
        self.lock = threading.RLock()
        self.feats = Features(self.catalog, state_dir)
        self.serving = ModelStore()
        self.split_models = ModelStore()
        self._load_live()
        self.full = Env(self._full_dataset(), self.feats, self.serving)
        self._build_split()
        self.split = Env(self.split_ds, self.feats, self.split_models)
        self.bandit = self._load_bandit()
        self.rng = np.random.default_rng()
        self.dirty_since, self.evaluation = None, {'state': 'idle'}
        threading.Thread(target=self._train_all, daemon=True).start()
        threading.Thread(target=self._refresh_loop, daemon=True).start()

    # ---------------- logging ----------------
    def log(self, message):
        line = time.strftime('%H:%M:%S ') + message
        self.log_lines = (self.log_lines + [line])[-200:]
        print(line, flush=True)

    # ---------------- live data ----------------
    def _load_live(self):
        self.live = defaultdict(list)
        for rec in self.ml_records:
            self.live[rec[0]].append(rec)
        self.app_records = []
        for rec in self.store.interaction_records(self.catalog):
            self.live[rec[0]].append(rec)
            self.app_records.append(rec)

    def record(self, key, item_idx, rating, count, ts):
        rec = (key, item_idx, rating, count, ts)
        with self.lock:
            self.live[key].append(rec)
            self.app_records.append(rec)
            self.dirty_since = self.dirty_since or time.time()

    def _full_dataset(self):
        return Dataset(self.catalog, self.ml_records + self.app_records, time.time(), 'full')

    def _refresh_loop(self):
        """Global statistics (popularity, similarities, neighbours) are rebuilt a few seconds after new interactions."""
        while True:
            time.sleep(2)
            if self.dirty_since and time.time() - self.dirty_since > 4:
                with self.lock:
                    self.dirty_since = None
                    records = self.ml_records + self.app_records
                self.full = Env(Dataset(self.catalog, records, time.time(), 'full'), self.feats, self.serving)

    def ctx(self, key, declared=(), allowed=None):
        """Context from the live history, so a new rating changes the recommendations immediately."""
        ds = self.full.ds
        merged = {}
        for _, item, rating, count, t in self.live.get(key, []):
            old = merged.get(item)
            if old is None:
                merged[item] = [rating, count, t]
            else:
                if rating == rating:
                    old[0] = rating
                old[1] += count
                old[2] = max(old[2], t)
        items = sorted(merged, key=lambda i: merged[i][2])
        arr = np.array([merged[i] for i in items], dtype=float).reshape(-1, 3)
        exclude = self.hidden.copy()  # titles withdrawn by an administrator are never recommended
        exclude[items] = True
        return Ctx(key, ds.uindex.get(key), np.array(items, dtype=np.int32), arr[:, 0], arr[:, 1], arr[:, 2],
                   time.time(), exclude, list(declared), allowed)

    # ---------------- administration ----------------
    def set_hidden(self, ids):
        self.hidden[:] = False
        for item_id in ids:
            if item_id in self.catalog.index:
                self.hidden[self.catalog.index[item_id]] = True

    def enabled(self, algo_id):
        return self.algo_config.get(algo_id, {}).get('enabled', True)

    def forget(self, key):
        """Drops a profile's app interactions from the live data (its MovieLens history, if any, stays)."""
        with self.lock:
            self.app_records = [r for r in self.app_records if r[0] != key]
            self.live[key] = [r for r in self.live.get(key, []) if r in self._ml_set(key)]
            self.dirty_since = self.dirty_since or time.time()

    def _ml_set(self, key):
        return set(rec for rec in self.ml_records if rec[0] == key) if key.startswith('ml:') else set()

    # ---------------- temporal split for evaluation and rankers ----------------
    def _build_split(self, ratio=0.8, seed=7):
        by_user = defaultdict(list)
        for rec in self.ml_records:
            by_user[rec[0]].append(rec)
        train, self.test = [], {}
        for user, recs in by_user.items():
            recs.sort(key=lambda r: r[4])
            cut = int(len(recs) * ratio)
            if len(recs) < 5 or cut == len(recs):
                train.extend(recs)
                continue
            train.extend(recs[:cut])
            self.test[user] = {r[1]: r[2] for r in recs[cut:]}
        self.split_ds = Dataset(self.catalog, train, self.anchor, 'split')
        users = sorted(self.test)
        np.random.default_rng(seed).shuffle(users)
        half = len(users) // 2
        self.eval_users, self.ranker_users = sorted(users[:half]), sorted(users[half:])

    # ---------------- training ----------------
    def _train(self, mid, env, label):
        st = env.models.status
        st[mid] = {'state': 'entraînement', 'started': time.time()}
        self.phase = f'{label} — {MODEL_SPECS[mid][0]}'
        try:
            model = MODEL_SPECS[mid][1]()
            if mid == 'two_tower':
                model.fit(env.ds, self.feats, log=self.log)
            else:
                model.fit(env.ds, log=self.log)
            env.models.models[mid] = model
            st[mid] = {'state': 'prêt', 'seconds': round(time.time() - st[mid]['started'], 1), 'curve': getattr(model, 'curve', [])}
        except Exception as error:
            traceback.print_exc()
            st[mid] = {'state': 'erreur', 'message': f'{type(error).__name__}: {error}'}
            self.log(f'Échec {mid} : {error}')

    def _train_rankers(self):
        st = self.split_models.status
        st['rankers'] = {'state': 'entraînement', 'started': time.time()}
        self.phase = 'Learning to Rank — candidats et caractéristiques'
        try:
            groups = build_groups(self.split, self.ranker_users,
                                  lambda key: {i: grade(r) for i, r in self.test[key].items()})
            rankers = Rankers().fit(groups, log=self.log)
            self.split_models.models['rankers'] = rankers
            self.serving.models['rankers'] = rankers
            info = {'state': 'prêt', 'seconds': round(time.time() - st['rankers']['started'], 1), 'curve': rankers.listnet_curve, **rankers.info}
            st['rankers'] = self.serving.status['rankers'] = info
        except Exception as error:
            traceback.print_exc()
            st['rankers'] = self.serving.status['rankers'] = {'state': 'erreur', 'message': str(error)}

    def _train_all(self):
        for mid in MODEL_SPECS:
            self.serving.status[mid] = {'state': 'en attente'}
        self.serving.status['rankers'] = {'state': 'en attente'}
        self.feats.load_embeddings(self.log)
        self.log(f'Représentation sémantique : {self.feats.embedding_kind}')
        for mid in GENERATORS:
            self._train(mid, self.full, 'Service')
        for mid in GENERATORS:
            self._train(mid, self.split, 'Évaluation')
        self._train_rankers()
        for mid in MODEL_SPECS:
            if mid not in GENERATORS:
                self._train(mid, self.full, 'Service')
        self.phase = 'Prêt'
        self.log('Tous les modèles de service sont prêts.')

    def retrain(self):
        def job():
            self.full = Env(self._full_dataset(), self.feats, self.serving)
            for mid in MODEL_SPECS:
                self._train(mid, self.full, 'Réentraînement')
            self.phase = 'Prêt'
            self.log('Réentraînement terminé.')
        threading.Thread(target=job, daemon=True).start()

    def ensure_split_models(self, needed):
        for mid in needed:
            if mid in MODEL_SPECS and mid not in self.split_models.models:
                self._train(mid, self.split, 'Évaluation')

    def status(self):
        return {'phase': self.phase, 'embedding': self.feats.embedding_kind, 'log': self.log_lines[-12:],
                'serving': self.serving.status, 'split': self.split_models.status,
                'ready': sum(1 for s in self.serving.status.values() if s.get('state') == 'prêt'),
                'total': len(self.serving.status)}

    # ---------------- bandits ----------------
    def _load_bandit(self):
        series = [i for i, it in enumerate(self.catalog.items) if it['kind'] == 'serie' and it['poster']]
        series.sort(key=lambda i: -self.catalog.items[i]['sitelinks'])
        arms = BanditArms(series[:24])
        for ev in self.store.bandit_events():
            policy = ev['context'].get('policy')
            if ev['type'] == 'bandit_impression':
                arms.round(policy)
                for item_id in ev['context'].get('items', []):
                    arms.update(policy, self.catalog.index.get(item_id), 0.0)
            elif ev['type'] == 'bandit_click':
                k = arms.pos.get(self.catalog.index.get(ev['item']))
                if k is not None and policy in arms.S and arms.S[policy][k] < arms.N[policy][k]:
                    arms.S[policy][k] += 1.0
        return arms

    def run(self, algo_id, ctx, overrides=None, env=None):
        """Parameters: registry defaults < administrator defaults < values chosen for this run."""
        admin = self.algo_config.get(algo_id, {}).get('params', {})
        return registry.run(algo_id, ctx, env or self.full, {**admin, **(overrides or {})})

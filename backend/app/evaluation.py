"""Offline evaluation on a temporal split (80 % / 20 % of each MovieLens user's ratings).

Protocol (explicit, reproducible):
- every model is fitted on the same training part only;
- learning-to-rank / stacking labels come from the *other* half of the users, so evaluation users never leak;
- candidate universe = films not seen in training (series have no MovieLens ground truth);
- relevant = test rating ≥ 4."""
import threading
import time

import numpy as np

from .algos.registry import REGISTRY
from .core import LIKE, make_ctx, top_k


def evaluate(engine, algo_ids, k=10, max_users=150, progress=lambda *_: None):
    env, ds = engine.split, engine.split_ds
    films = ds.catalog.is_film
    users = [u for u in engine.eval_users if any(r >= LIKE for r in engine.test[u].values())][:max_users]
    pop = ds.item_count
    E = engine.feats.E
    results = []
    for n, algo_id in enumerate(algo_ids, 1):
        algo = REGISTRY[algo_id]
        progress(f'{algo.name} ({n}/{len(algo_ids)})', n / len(algo_ids))
        m = {'precision': [], 'recall': [], 'ndcg': [], 'map': [], 'hit': [], 'ild': [], 'novelty': []}
        recommended, errors, t0, failed = set(), [], time.time(), None
        for key in users:
            ctx = make_ctx(ds, key, allowed=films)
            relevant = {i for i, r in engine.test[key].items() if r >= LIKE}
            try:
                _, p, out = engine.run(algo_id, ctx, env=env)
                rec = [i for i, _ in top_k(out, ctx, k)]
            except Exception as error:
                failed = f'{type(error).__name__}: {error}'
                break
            hits = [1 if i in relevant else 0 for i in rec]
            m['precision'].append(sum(hits) / k)
            m['recall'].append(sum(hits) / len(relevant))
            m['ndcg'].append(_ndcg_binary(hits, len(relevant), k))
            m['map'].append(_ap(hits, len(relevant), k))
            m['hit'].append(1.0 if any(hits) else 0.0)
            if len(rec) > 1:
                S = E[rec] @ E[rec].T
                m['ild'].append(float((1 - S[np.triu_indices(len(rec), 1)]).mean()))
            if rec:
                m['novelty'].append(float(np.mean(-np.log2((pop[rec] + 1) / (ds.nu + 1)))))
            recommended.update(rec)
            if algo.predict is not None:
                items = np.array(list(engine.test[key]))
                pred = algo.predict(ctx, env, p, items)
                errors.extend(pred - np.array([engine.test[key][i] for i in items]))
        row = {'id': algo_id, 'name': algo.name, 'chapter': algo.chapter, 'family': algo.family, 'users': len(users), 'k': k}
        if failed:
            row['error'] = failed
        else:
            row.update({name: round(float(np.mean(v)), 4) if v else None for name, v in m.items()})
            row['coverage'] = round(len(recommended) / int(films.sum()), 4)
            row['ms_per_user'] = round(1000 * (time.time() - t0) / max(len(users), 1), 1)
            if errors:
                e = np.array(errors)
                row['rmse'], row['mae'] = round(float(np.sqrt(np.mean(e ** 2))), 4), round(float(np.mean(np.abs(e))), 4)
        results.append(row)
    return {'users': len(users), 'k': k, 'results': results,
            'protocol': 'Découpage temporel 80/20 par spectateur MovieLens ; pertinent = note ≥ 4 ; univers = films non vus ; '
                        'modèles appris sur la partie entraînement ; rankers appris sur une autre moitié des spectateurs.'}


def _ndcg_binary(hits, n_relevant, k):
    dcg = sum(h / np.log2(r + 2) for r, h in enumerate(hits[:k]))
    idcg = sum(1 / np.log2(r + 2) for r in range(min(n_relevant, k)))
    return dcg / idcg if idcg else 0.0


def _ap(hits, n_relevant, k):
    score, found = 0.0, 0
    for r, h in enumerate(hits[:k], 1):
        if h:
            found += 1
            score += found / r
    return score / min(n_relevant, k) if n_relevant else 0.0


def start(engine, algo_ids, k, max_users):
    if engine.evaluation.get('state') == 'running':
        return engine.evaluation

    def job():
        state = engine.evaluation = {'state': 'running', 'message': 'Préparation des modèles d’évaluation…', 'progress': 0.0}
        try:
            needed = {REGISTRY[a].model for a in algo_ids if REGISTRY[a].model and REGISTRY[a].model != 'rankers'}
            engine.ensure_split_models(sorted(needed))

            def progress(message, fraction):
                state.update(message=message, progress=round(fraction, 3))
            result = evaluate(engine, algo_ids, k, max_users, progress)
            engine.evaluation = {'state': 'done', 'finished': time.time(), **result}
            engine.store.set_setting('last_evaluation', engine.evaluation)
        except Exception as error:
            engine.evaluation = {'state': 'error', 'message': f'{type(error).__name__}: {error}'}
    threading.Thread(target=job, daemon=True).start()
    return {'state': 'running'}

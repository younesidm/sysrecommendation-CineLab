"""End-to-end smoke test: train everything, run every algorithm for an old and a new user, evaluate a few.

docker run --rm -v <backend>:/app -v cinelab_state:/var/lib/cinelab -w /app cinelab-deps python -m tests.smoke
"""
import sys
import time
import traceback

import numpy as np

from app.algos.registry import ALGOS
from app.core import top_k
from app.db import Store
from app.engine import Engine
from app.evaluation import evaluate

store = Store('sqlite:////tmp/smoke.db')
t0 = time.time()
engine = Engine(store, '/var/lib/cinelab')
print(f'engine ready to serve in {time.time() - t0:.1f}s; items={engine.catalog.n}', flush=True)
while engine.phase != 'Prêt':
    time.sleep(5)
print(f'training done in {time.time() - t0:.0f}s', flush=True)
for mid, st in {**engine.serving.status}.items():
    print(f"  {mid:10s} {st.get('state'):12s} {st.get('seconds', '')} {st.get('message', '')}")

old = 'ml:1'
new = 'p:999'
engine.record(new, engine.catalog.index[engine.catalog.ids[0]], 5.0, 1.0, time.time())
failures = 0
for algo in ALGOS:
    if algo.kind == 'bandit':
        continue
    for key, declared in ((old, []), (new, ['Sci-Fi']), ('p:empty', ['Comedy'])):
        try:
            ctx = engine.ctx(key, declared)
            a, p, out = engine.run(algo.id, ctx)
            rec = top_k(out, ctx, 10)
            reason = algo.explain(ctx, engine.full, rec[0][0], out, p) if rec and algo.explain else None
            if key == old:
                print(f'{algo.id:18s} {len(rec):2d} recs  top={engine.catalog.items[rec[0][0]]["title"] if rec else "-":35.35s} why={str(reason)[:60]}')
            if not rec:
                print(f'   !! {algo.id} gave nothing for {key}')
        except Exception:
            failures += 1
            print(f'FAIL {algo.id} for {key}')
            traceback.print_exc()

res = evaluate(engine, ['popularity', 'bayes_mean', 'tfidf', 'item_knn', 'mf_sgd', 'ials', 'lambdamart', 'hybrid_pipeline'], 10, 40)
for row in res['results']:
    print({k: row.get(k) for k in ('id', 'precision', 'ndcg', 'coverage', 'rmse', 'error')})
print('failures:', failures)
sys.exit(1 if failures else 0)

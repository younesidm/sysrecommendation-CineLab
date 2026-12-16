"""Quick check that SASRec scores short histories (1 item) without NaN."""
import time

import numpy as np

from app.algos.neural import SASRec
from app.core import Catalog, Dataset, load_movielens_ratings, make_ctx, top_k

cat = Catalog.load()
ds = Dataset(cat, load_movielens_ratings(cat, time.time()), time.time())
m = SASRec(epochs=3).fit(ds, log=print)
for key in ('ml:1', 'ml:2'):
    ctx = make_ctx(ds, key)
    for n in (1, 3, ctx.n):
        sub = make_ctx(ds, key)
        sub.items, sub.ratings, sub.counts, sub.ts = ctx.items[:n], ctx.ratings[:n], ctx.counts[:n], ctx.ts[:n]
        out = m.scores(sub, None, {})
        print(key, n, 'nan' if np.isnan(out.scores).any() else 'ok', [cat.items[i]['title'] for i, _ in top_k(out, sub, 3)])

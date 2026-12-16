"""Checks the administration API end to end on the real catalogue, with a throwaway SQLite database.

Run inside the API image:  python -m tests.admin_check
(models train in the background; the checks only use algorithms that need no trained model)
"""
import os
import tempfile

tmp = tempfile.mkdtemp()
os.environ.update(DATABASE_URL=f'sqlite:///{tmp}/admin.db', CINELAB_STATE=tmp, CINELAB_ADMIN_PASSWORD='test-password',
                  HF_HUB_OFFLINE='1')

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


def check(cond, label):
    print(('OK   ' if cond else 'FAIL ') + label)
    if not cond:
        raise SystemExit(1)


with TestClient(app) as c:
    check(c.post('/admin/login', json={'password': 'wrong'}).status_code == 401, 'wrong password refused')
    check(c.get('/admin/overview').status_code == 401, 'admin API closed without a session')
    token = c.post('/admin/login', json={'password': 'test-password'}).json()['token']
    H = {'Authorization': f'Bearer {token}'}
    check(c.get('/admin/overview', headers=H).status_code == 200, 'overview with a session')
    check(c.post('/lab/retrain').status_code in (404, 405), 'retraining no longer public')

    profile = c.get('/profiles').json()[0]['id']
    found = c.get('/admin/titles', params={'q': 'matrix'}, headers=H).json()
    check(found['total'] >= 1, f"content search finds Matrix ({found['total']})")
    tid = found['items'][0]['id']

    r = c.patch(f'/admin/titles/{tid}', json={'title': 'Matrix (édité)', 'trailer': 'https://www.youtube.com/watch?v=vKQi3bBA1y8'}, headers=H)
    if r.status_code != 200:
        print(r.status_code, r.text[:800])
    check(r.status_code == 200 and r.json()['title'] == 'Matrix (édité)' and r.json()['trailer'] == 'vKQi3bBA1y8', 'edit title + trailer link')
    check(c.get(f'/titles/{tid}').json()['title'] == 'Matrix (édité)', 'edit visible to users')
    check(c.patch(f'/admin/titles/{tid}', json={'trailer': 'not a video'}, headers=H).status_code == 422, 'invalid trailer refused')
    check(c.patch(f'/admin/titles/{tid}', json={'poster': 'http://x/y.jpg'}, headers=H).status_code == 422, 'non-https poster refused')
    r = c.post(f'/admin/titles/{tid}/reset', headers=H).json()
    check(r['title'] != 'Matrix (édité)' and not r['edited'], 'reset restores the original')

    c.put(f'/admin/titles/{tid}/hidden', json={'value': True}, headers=H)
    check(c.get(f'/titles/{tid}').status_code == 404, 'hidden title: detail page gone')
    check(tid not in [i['id'] for i in c.get('/search', params={'q': 'matrix'}).json()['items']], 'hidden title: not in search')
    home = c.get('/home', params={'profile': profile}).json()
    check(all(i['id'] != tid for row in home['rows'] for i in row['items']), 'hidden title: not on the home page')
    c.put(f'/admin/titles/{tid}/hidden', json={'value': False}, headers=H)
    check(c.get(f'/titles/{tid}').status_code == 200, 'unhidden title is back')

    c.put(f'/admin/titles/{tid}/featured', json={'value': True}, headers=H)
    home = c.get('/home', params={'profile': profile}).json()
    editorial = [r for r in home['rows'] if r['id'] == 'editorial']
    check(editorial and editorial[0]['items'][0]['id'] == tid, 'featured title in the editorial row')
    check(home['hero'] and home['hero']['id'] == tid, 'featured title becomes the spotlight')
    c.put(f'/admin/titles/{tid}/featured', json={'value': False}, headers=H)

    check(c.put('/admin/algorithms/popularity', json={'enabled': False}, headers=H).status_code == 200, 'disable popularity')
    check(c.post('/lab/run/popularity', json={'profile': profile}).status_code == 403, 'disabled algorithm refused to users')
    check(c.post('/lab/run/popularity', json={'profile': profile}, headers=H).status_code == 200, 'admin can still test it')
    home = c.get('/home', params={'profile': profile}).json()
    check(all(r.get('algo') != 'popularity' for r in home['rows']), 'disabled algorithm leaves the home page')
    c.put('/admin/algorithms/popularity', json={'enabled': True}, headers=H)

    algos = c.get('/admin/algorithms', headers=H).json()['algorithms']
    tunable = next(a for a in algos if a['kind'] == 'ranking' and not a['model']
                   and any('min' in p for p in a['params'].values()))
    name, spec = next((k, p) for k, p in tunable['params'].items() if 'min' in p)
    r = c.put(f"/admin/algorithms/{tunable['id']}", json={'enabled': True, 'params': {name: spec['max']}}, headers=H)
    check(r.status_code == 200 and r.json()['values'][name] == spec['max'], f"tune {tunable['id']}.{name} = {spec['max']}")
    run = c.post(f"/lab/run/{tunable['id']}", json={'profile': profile}).json()
    check(run['params'][name] == spec['max'], 'tuned default used by runs')
    bad = c.put(f"/admin/algorithms/{tunable['id']}", json={'params': {name: spec['max'] * 100 + 1}}, headers=H)
    check(bad.status_code == 422, 'out-of-range parameter refused')
    c.put(f"/admin/algorithms/{tunable['id']}", json={'enabled': True, 'params': {}}, headers=H)

    rows = c.get('/admin/home-rows', headers=H).json()['rows']
    cfg = [{'id': r['id'], 'title': r['title'], 'algo': r['algo'], 'enabled': r['enabled']} for r in rows]
    cfg.insert(0, cfg.pop(next(i for i, r in enumerate(cfg) if r['id'] == 'best')))
    cfg[0].update(title='Classiques', algo='popularity')
    next(r for r in cfg if r['id'] == 'top10')['enabled'] = False
    check(c.put('/admin/home-rows', json=cfg, headers=H).status_code == 200, 'save home rows')
    home = c.get('/home', params={'profile': profile}).json()
    check(home['rows'][0]['title'] == 'Classiques' and home['rows'][0]['algo'] == 'popularity', 'reordered, renamed, new algorithm')
    check(all(r['id'] != 'top10' for r in home['rows']), 'disabled row hidden')
    check(c.put('/admin/home-rows', json=cfg[:-1], headers=H).status_code == 422, 'incomplete row list refused')
    c.delete('/admin/home-rows', headers=H)

    p = c.post('/profiles', json={'name': 'Test', 'genres': ['Comedy']}).json()
    c.post('/rate', json={'profile': p['id'], 'item': tid, 'value': 'love'})
    check(c.get('/history', params={'profile': p['id']}).json()['count'] == 1, 'new profile has one rating')
    c.post(f"/admin/profiles/{p['id']}/reset", headers=H)
    check(c.get('/history', params={'profile': p['id']}).json()['count'] == 0, 'history reset')
    check(c.delete(f"/admin/profiles/{p['id']}", headers=H).status_code == 204, 'profile deleted')

    check(c.post('/admin/bandits/reset', headers=H).status_code == 200, 'bandit statistics reset')
    c.post('/admin/logout', headers=H)
    check(c.get('/admin/overview', headers=H).status_code == 401, 'logout closes the session')
print('all admin checks passed')

import { useEffect, useMemo, useState } from 'react'
import { api, post, Profile, Title, years } from './api'
import { Actions, Art, loadYouTubeApi, reportTrailer } from './components'

type Param = { default: number | string; min?: number; max?: number; step?: number; choices?: string[]; label: string; help: string }
export type Algo = {
  id: string; name: string; chapter: number; chapter_title: string; family: string; summary: string; formula: string; steps: string[]
  params: Record<string, Param>; model: string | null; kind: string; simplified: boolean; personalized: boolean; rating_prediction: boolean
  model_status?: { state: string; seconds?: number; message?: string }; enabled: boolean
}
export type AlgoData = { chapters: { id: number; title: string }[]; algorithms: Algo[] }
type RunResult = { items: Title[]; info: Record<string, unknown>; params: Record<string, unknown>; ms: number; algo_name: string }
type Tab = 'algos' | 'compare' | 'bandits' | 'eval'
export const COLORS = ['#1fd37a', '#ffffff', '#1fd37a', '#ffffff', '#8ff0bf', 'rgba(255,255,255,.55)']
const DASHES = ['', '', '7 5', '7 5', '2 4', '2 4']

export function useAlgorithms(onError: (m: string) => void) {
  const [data, setData] = useState<AlgoData | null>(null)
  useEffect(() => {
    const load = () => api<AlgoData>('/lab/algorithms').then(setData).catch(e => onError(e.message))
    load()
    const t = setInterval(load, 20000)
    return () => clearInterval(t)
  }, [onError])
  return data
}

/* Viewer side: try the algorithms the platform offers, compare them, watch the bandits, read the leaderboard. */
export default function Lab({ profile, profiles, selected, setSelected, actions, onError }: {
  profile: Profile; profiles: Profile[]; selected: string | null; setSelected: (id: string) => void; actions: Actions; onError: (m: string) => void
}) {
  const [tab, setTab] = useState<Tab>('algos')
  const all = useAlgorithms(onError)
  const data = all && { ...all, algorithms: all.algorithms.filter(a => a.enabled) }
  useEffect(() => { if (selected) setTab('algos') }, [selected])
  const tabs: [Tab, string][] = [['algos', 'Essayer un algorithme'], ['compare', 'Comparer deux algorithmes'], ['bandits', 'Bandits'], ['eval', 'Classement']]
  return (
    <div className="lab">
      <div className="lab-head">
        <span className="eyebrow">Lab des algorithmes</span>
        <h1>Testez les algorithmes sur vos goûts</h1>
        <p>Chaque rangée de l’accueil est produite par un algorithme du cours (chapitres 2 à 7, et versions simplifiées des chapitres 8 à 10).
          Lancez-les sur votre profil, changez leurs paramètres, mettez-en deux face à face. Vos avis et vos bandes-annonces modifient les résultats en direct.</p>
      </div>
      <div className="tabs" role="tablist">{tabs.map(([t, l]) => <button key={t} role="tab" aria-selected={tab === t} className={tab === t ? 'on' : ''} onClick={() => setTab(t)}>{l}</button>)}</div>
      {!data && <p className="empty">Chargement des algorithmes…</p>}
      {tab === 'algos' && data && <Algorithms data={data} profile={profile} profiles={profiles} selected={selected} setSelected={setSelected} actions={actions} />}
      {tab === 'compare' && data && <Compare algos={data.algorithms.filter(a => a.kind === 'ranking')} profile={profile} profiles={profiles} actions={actions} />}
      {tab === 'bandits' && <Bandits actions={actions} onError={onError} />}
      {tab === 'eval' && data && <Evaluation algos={data.algorithms.filter(a => a.kind === 'ranking')} onError={onError} />}
    </div>
  )
}

export function StateDot({ state }: { state?: string }) {
  const cls = state === 'prêt' ? 'ready' : state === 'entraînement' ? 'training' : state === 'erreur' ? 'error' : ''
  return <span className={'dot ' + cls} title={state} />
}

export function Algorithms({ data, profile, profiles, selected, setSelected, actions }: {
  data: AlgoData; profile: Profile; profiles: Profile[]; selected: string | null; setSelected: (id: string) => void; actions: Actions
}) {
  const algo = data.algorithms.find(a => a.id === selected) || data.algorithms[0]
  if (!algo) return <p className="empty">Aucun algorithme n’est disponible pour le moment.</p>
  return (
    <div className="lab-grid">
      <aside className="algo-list">
        {data.chapters.map(c => {
          const list = data.algorithms.filter(a => a.chapter === c.id)
          if (!list.length) return null
          return (
            <div key={c.id}>
              <h4>Ch. {String(c.id).padStart(2, '0')} <span>{c.title}</span></h4>
              {list.map(a => (
                <button key={a.id} className={a.id === algo.id ? 'on' : ''} onClick={() => setSelected(a.id)}>
                  {a.model ? <StateDot state={a.model_status?.state} /> : <span className="dot ready" />}{a.name}
                </button>
              ))}
            </div>
          )
        })}
      </aside>
      <AlgoPanel key={algo.id} algo={algo} profile={profile} profiles={profiles} actions={actions} />
    </div>
  )
}

/* Two algorithms on the same profile, side by side; titles found by both are marked. */
function Compare({ algos, profile, profiles, actions }: { algos: Algo[]; profile: Profile; profiles: Profile[]; actions: Actions }) {
  const pick = (...ids: string[]) => ids.find(id => algos.some(a => a.id === id)) || algos[0]?.id || ''
  const [left, setLeft] = useState(() => pick('popularity', 'bayes_mean'))
  const [right, setRight] = useState(() => pick('hybrid_pipeline', 'hybrid_adaptive', 'tfidf', 'item_knn'))
  const [who, setWho] = useState(profile.id)
  const [kind, setKind] = useState('')
  const [res, setRes] = useState<Record<'left' | 'right', RunResult | string | null>>({ left: null, right: null })
  const [busy, setBusy] = useState(false)
  async function run() {
    setBusy(true)
    const one = (id: string) => post<RunResult>(`/lab/run/${id}`, { profile: who, k: 10, kind: kind || null }).catch(e => (e as Error).message)
    const [l, r] = await Promise.all([one(left), one(right)])
    setRes({ left: l, right: r })
    setBusy(false)
  }
  useEffect(() => { if (left && right) run() }, [left, right, who, kind]) // eslint-disable-line react-hooks/exhaustive-deps
  const ids = (r: RunResult | string | null) => new Set(typeof r === 'object' && r ? r.items.map(t => t.id) : [])
  const a = ids(res.left), b = ids(res.right)
  const common = new Set([...a].filter(x => b.has(x)))
  const union = new Set([...a, ...b]).size
  const column = (side: 'left' | 'right', value: string, set: (v: string) => void) => {
    const r = res[side]
    return (
      <section className="panel compare-col">
        <select className="select" value={value} onChange={e => set(e.target.value)} aria-label={side === 'left' ? 'Algorithme A' : 'Algorithme B'}>
          {algos.map(x => <option key={x.id} value={x.id}>ch.{String(x.chapter).padStart(2, '0')} · {x.name}</option>)}
        </select>
        {typeof r === 'string' && <p className="warn" style={{ marginTop: 14 }}>{r}</p>}
        {typeof r === 'object' && r && (
          <>
            <p className="note" style={{ margin: '10px 0' }}>{r.ms} ms · {r.items.length} titres</p>
            <div className="cmp-list">
              {r.items.map((t, i) => (
                <button key={t.id} className={'cmp-row' + (common.has(t.id) ? ' common' : '')} onClick={() => actions.open(t.id)}>
                  <span className="pos">{String(i + 1).padStart(2, '0')}</span>
                  <span className="thumb"><Art t={t} /></span>
                  <span className="t"><b>{t.title}</b><small>{t.reason || (t.score != null ? `score ${t.score}` : years(t))}</small></span>
                  {common.has(t.id) && <span className="both" title="Proposé par les deux algorithmes">A∩B</span>}
                </button>
              ))}
            </div>
          </>
        )}
      </section>
    )
  }
  return (
    <>
      <section className="panel">
        <div className="run-bar" style={{ marginTop: 0 }}>
          <label className="note">Profil&nbsp;
            <select className="select" value={who} onChange={e => setWho(Number(e.target.value))}>{profiles.map(p => <option key={p.id} value={p.id}>{p.name}{p.movielens ? ' (MovieLens)' : ''}</option>)}</select>
          </label>
          <label className="note">Catalogue&nbsp;
            <select className="select" value={kind} onChange={e => setKind(e.target.value)}><option value="">Tout</option><option value="film">Films</option><option value="serie">Séries</option></select>
          </label>
          <button className="btn btn-brand btn-sm" onClick={run} disabled={busy}>{busy ? 'Calcul…' : 'Relancer'}</button>
          {union > 0 && <span className="note"><b style={{ color: 'var(--green)' }}>{common.size}</b> titre{common.size > 1 ? 's' : ''} en commun sur {union} · recouvrement (Jaccard) {(common.size / union).toFixed(2)}</span>}
        </div>
      </section>
      <div className="two">
        {column('left', left, setLeft)}
        {column('right', right, setRight)}
      </div>
    </>
  )
}

export function AlgoPanel({ algo, profile, profiles, actions }: { algo: Algo; profile: Profile; profiles: Profile[]; actions: Actions }) {
  const defaults = useMemo(() => Object.fromEntries(Object.entries(algo.params).map(([k, p]) => [k, p.default])), [algo])
  const [params, setParams] = useState<Record<string, number | string>>(defaults)
  const [who, setWho] = useState(profile.id)
  const [kind, setKind] = useState('')
  const [result, setResult] = useState<RunResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  async function run() {
    setBusy(true); setErr('')
    try { setResult(await post<RunResult>(`/lab/run/${algo.id}`, { profile: who, params, k: 20, kind: kind || null })) }
    catch (e) { setErr((e as Error).message); setResult(null) }
    finally { setBusy(false) }
  }
  useEffect(() => { if (algo.kind !== 'bandit') run() }, [who, kind]) // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div>
      <section className="panel">
        <span className="eyebrow">Chapitre {algo.chapter} · {algo.chapter_title}</span>
        <h2>{algo.name}</h2>
        <div style={{ margin: '6px 0 14px' }}>
          <span className="pill brand">{algo.family}</span>
          {algo.personalized ? <span className="pill">Personnalisé</span> : <span className="pill">Non personnalisé</span>}
          {algo.rating_prediction && <span className="pill">Prédit des notes</span>}
          {algo.model && <span className="pill">Modèle entraîné : {algo.model_status?.state || 'en attente'}{algo.model_status?.seconds ? ` (${algo.model_status.seconds} s)` : ''}</span>}
          {algo.simplified && <span className="pill white">Version simplifiée (chapitre non publié)</span>}
        </div>
        <p style={{ lineHeight: 1.6, color: 'rgba(255,255,255,.85)', margin: 0 }}>{algo.summary}</p>
        <h3>Formule</h3>
        <div className="formula">{algo.formula}</div>
        <h3>Étapes</h3>
        <ol className="steps">{algo.steps.map((s, i) => <li key={i}>{s}</li>)}</ol>
      </section>
      {algo.kind === 'bandit' ? (
        <section className="panel"><p className="note">Les bandits choisissent la rangée « À découvrir : séries » de l’accueil. Leurs statistiques en direct et une simulation de regret sont dans l’onglet <b>Bandits</b>.</p></section>
      ) : (
        <section className="panel">
          <h3 style={{ marginTop: 0 }}>Essayer</h3>
          {Object.keys(algo.params).length > 0 && (
            <div className="params">
              {Object.entries(algo.params).map(([k, p]) => (
                <label key={k} className="param">
                  <span>{p.label} <span className="val">{String(params[k])}</span></span>
                  {p.choices
                    ? <select value={String(params[k])} onChange={e => setParams({ ...params, [k]: e.target.value })}>{p.choices.map(c => <option key={c}>{c}</option>)}</select>
                    : <input type="range" min={p.min} max={p.max} step={p.step} value={Number(params[k])} onChange={e => setParams({ ...params, [k]: Number(e.target.value) })} />}
                  {p.help && <small>{p.help}</small>}
                </label>
              ))}
            </div>
          )}
          <div className="run-bar">
            <label className="note">Profil&nbsp;
              <select className="select" value={who} onChange={e => setWho(Number(e.target.value))}>{profiles.map(p => <option key={p.id} value={p.id}>{p.name}{p.movielens ? ' (MovieLens)' : ''}</option>)}</select>
            </label>
            <label className="note">Catalogue&nbsp;
              <select className="select" value={kind} onChange={e => setKind(e.target.value)}><option value="">Tout</option><option value="film">Films</option><option value="serie">Séries</option></select>
            </label>
            <button className="btn btn-brand btn-sm" onClick={run} disabled={busy}>{busy ? 'Calcul…' : 'Lancer'}</button>
            <button className="btn btn-info btn-sm" onClick={() => setParams(defaults)}>Paramètres par défaut</button>
            {result && <span className="note">{result.ms} ms</span>}
          </div>
          {err && <p className="warn" style={{ marginTop: 14 }}>{err}</p>}
          {result && (
            <>
              <div className="results">
                {result.items.map((t, i) => (
                  <button key={t.id} className="result" onClick={() => actions.open(t.id)}>
                    <div className="art"><Art t={t} /><span className="rank-no">#{i + 1}</span></div>
                    <div className="txt"><b>{t.title}</b><span className="score">score {t.score ?? '—'}</span>{t.reason && <div className="reason">{t.reason}</div>}</div>
                  </button>
                ))}
              </div>
              {result.items.length === 0 && <p className="empty">Aucun titre (tout est déjà vu ou filtré).</p>}
              {Object.keys(result.info).length > 0 && <><h3>Détails du calcul</h3><pre className="info-json">{JSON.stringify(result.info, null, 2)}</pre></>}
            </>
          )}
        </section>
      )}
    </div>
  )
}

type EvalRow = { id: string; name: string; chapter: number; error?: string; [m: string]: unknown }
const METRICS: [string, string, boolean][] = [['precision', 'P@k', true], ['recall', 'R@k', true], ['ndcg', 'NDCG@k', true], ['map', 'MAP@k', true], ['hit', 'HitRate', true],
  ['coverage', 'Couverture', true], ['ild', 'Diversité', true], ['novelty', 'Nouveauté', true], ['rmse', 'RMSE', false], ['mae', 'MAE', false], ['ms_per_user', 'ms / util.', false]]

export function Evaluation({ algos, onError, canRun = false }: { algos: Algo[]; onError: (m: string) => void; canRun?: boolean }) {
  const [state, setState] = useState<any>(null)
  const [chosen, setChosen] = useState<string[]>(['popularity', 'bayes_mean', 'tfidf', 'item_knn', 'mf_sgd', 'ials', 'bpr', 'lambdamart', 'hybrid_rrf', 'hybrid_pipeline', 'lightgcn'])
  const [k, setK] = useState(10)
  const [users, setUsers] = useState(150)
  const [sort, setSort] = useState('ndcg')
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout>
    const load = () => api('/lab/evaluate').then(s => { setState(s); if (s.state === 'running') timer = setTimeout(load, 2000) }).catch(e => onError(e.message))
    load()
    return () => clearTimeout(timer)
  }, [onError, state?.state === 'running'])  // eslint-disable-line react-hooks/exhaustive-deps
  async function start() {
    try { await post('/admin/evaluate', { algos: chosen, k, users }); setState({ state: 'running', progress: 0, message: 'Démarrage…' }) }
    catch (e) { onError((e as Error).message) }
  }
  const rows: EvalRow[] = state?.results || []
  const best: Record<string, number> = {}
  for (const [m, , higher] of METRICS) {
    const vals = rows.map(r => r[m]).filter((v): v is number => typeof v === 'number')
    if (vals.length) best[m] = higher ? Math.max(...vals) : Math.min(...vals)
  }
  const higher = METRICS.find(m => m[0] === sort)?.[2] ?? true
  const sorted = [...rows].sort((a, b) => ((b[sort] as number) ?? -1e9) * (higher ? 1 : -1) - ((a[sort] as number) ?? -1e9) * (higher ? 1 : -1))
  return (
    <>
      {!canRun && (
        <section className="panel"><p className="note" style={{ margin: 0 }}>Classement hors ligne des algorithmes : on cache les 20 % les plus récents de l’historique de chaque spectateur MovieLens et on mesure qui les retrouve le mieux. Les évaluations sont lancées depuis l’administration ; cliquez sur un en-tête pour trier.</p></section>
      )}
      {canRun && <section className="panel">
        <h3 style={{ marginTop: 0 }}>Algorithmes à comparer</h3>
        <div className="checks">
          {algos.map(a => (
            <label key={a.id}><input type="checkbox" checked={chosen.includes(a.id)} onChange={() => setChosen(c => c.includes(a.id) ? c.filter(x => x !== a.id) : [...c, a.id])} />
              <span>{a.name} <span style={{ color: 'var(--dim)' }}>· ch. {a.chapter}</span></span></label>
          ))}
        </div>
        <div className="run-bar">
          <button className="btn btn-info btn-sm" onClick={() => setChosen(algos.map(a => a.id))}>Tout cocher</button>
          <label className="note">k = <select className="select" value={k} onChange={e => setK(Number(e.target.value))}>{[5, 10, 20].map(v => <option key={v}>{v}</option>)}</select></label>
          <label className="note">Spectateurs testés <select className="select" value={users} onChange={e => setUsers(Number(e.target.value))}>{[50, 150, 300].map(v => <option key={v}>{v}</option>)}</select></label>
          <button className="btn btn-brand btn-sm" disabled={!chosen.length || state?.state === 'running'} onClick={start}>Lancer l’évaluation</button>
        </div>
        <p className="note" style={{ marginTop: 14 }}>Protocole : découpage temporel 80/20 de l’historique de chaque spectateur MovieLens. Les modèles sont réentraînés sur la seule partie
          « passé » ; on mesure s’ils retrouvent les films notés ≥ 4 dans la partie « futur ». Les modèles d’apprentissage de classement apprennent sur une autre moitié des spectateurs (pas de fuite).
          La première évaluation d’un modèle neuronal peut prendre quelques minutes.</p>
      </section>}
      {state?.state === 'running' && (
        <section className="panel"><p className="note">{state.message}</p><div className="progress"><i style={{ width: `${100 * (state.progress || 0)}%` }} /></div></section>
      )}
      {state?.state === 'error' && <section className="panel warn">{state.message}</section>}
      {rows.length > 0 && (
        <section className="panel">
          <h3 style={{ marginTop: 0 }}>Résultats ({state.users} spectateurs, k = {state.k}) <span className="note">— cliquez sur un en-tête pour trier ; meilleure valeur en vert</span></h3>
          <div className="table-wrap">
            <table className="data">
              <thead><tr><th>Algorithme</th>{METRICS.map(([m, l]) => <th key={m} onClick={() => setSort(m)} style={{ color: sort === m ? 'var(--green)' : undefined }}>{l.replace('k', String(state.k))}</th>)}</tr></thead>
              <tbody>
                {sorted.map(r => (
                  <tr key={r.id}>
                    <td>{r.name} <span style={{ color: 'var(--dim)' }}>ch. {r.chapter}</span></td>
                    {r.error ? <td colSpan={METRICS.length} style={{ textAlign: 'left' }} className="warn">{r.error}</td>
                      : METRICS.map(([m]) => <td key={m} className={r[m] === best[m] ? 'best' : ''}>{typeof r[m] === 'number' ? (r[m] as number).toFixed(m === 'ms_per_user' ? 1 : 3) : '—'}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <BarChart rows={sorted.filter(r => typeof r[sort] === 'number')} metric={sort} label={METRICS.find(m => m[0] === sort)?.[1] || sort} />
        </section>
      )}
    </>
  )
}

function BarChart({ rows, metric, label }: { rows: EvalRow[]; metric: string; label: string }) {
  if (!rows.length) return null
  const max = Math.max(...rows.map(r => r[metric] as number)) || 1
  const h = 22
  return (
    <svg className="chart" viewBox={`0 0 760 ${rows.length * h + 30}`} role="img" aria-label={`Comparaison : ${label}`} style={{ marginTop: 20 }}>
      {rows.map((r, i) => {
        const v = r[metric] as number
        return (
          <g key={r.id} transform={`translate(0 ${i * h + 4})`}>
            <text x="230" y="14" textAnchor="end">{r.name.length > 34 ? r.name.slice(0, 33) + '…' : r.name}</text>
            <rect x="240" y="3" height="14" width={Math.max(2, 440 * v / max)} fill="var(--green)" rx="2" opacity={0.85} />
            <text x={248 + 440 * v / max} y="14">{v.toFixed(3)}</text>
          </g>
        )
      })}
    </svg>
  )
}

const POLICY_NAMES: Record<string, string> = { greedy: 'Glouton', epsilon_greedy: 'ε-glouton', ucb1: 'UCB1', thompson: 'Thompson' }

export function Bandits({ actions, onError, admin = false }: { actions: Actions; onError: (m: string) => void; admin?: boolean }) {
  const [data, setData] = useState<any>(null)
  const [view, setView] = useState('thompson')
  const [sim, setSim] = useState<any>(null)
  const [simBusy, setSimBusy] = useState(false)
  const [cfg, setCfg] = useState({ horizon: 2000, runs: 20, epsilon: 0.1, arms: 8 })
  const load = () => api('/lab/bandits').then(d => { setData(d); setView(v => v || d.active.policy) }).catch(e => onError(e.message))
  useEffect(() => { load() }, [])  // eslint-disable-line react-hooks/exhaustive-deps
  async function activate(policy: string) {
    try { await post('/admin/bandits/policy', { policy, epsilon: cfg.epsilon }, 'PUT') } catch (e) { onError((e as Error).message) }
    load()
  }
  async function reset() {
    if (!confirm('Effacer toutes les statistiques des bandits (affichages et clics) ? Cette action est définitive.')) return
    try { await post('/admin/bandits/reset', {}); load() } catch (e) { onError((e as Error).message) }
  }
  async function simulate() {
    setSimBusy(true)
    try { setSim(await post('/lab/bandits/simulate', cfg)) } catch (e) { onError((e as Error).message) } finally { setSimBusy(false) }
  }
  const pol = data?.policies[view]
  return (
    <>
      <section className="panel">
        <h3 style={{ marginTop: 0 }}>Bandits en production : rangée « À découvrir : séries »</h3>
        <p className="note">Bras = 24 séries populaires, sans notes MovieLens (démarrage à froid côté objet). Chaque affichage de la rangée est une impression, un clic ou une lecture de bande-annonce
          depuis cette rangée est une récompense. Chaque politique garde ses propres statistiques ; seule la politique active choisit la rangée.</p>
        {admin ? (
          <div className="run-bar">
            {['epsilon_greedy', 'ucb1', 'thompson'].map(p => (
              <button key={p} className={'btn btn-sm ' + (data?.active.policy === p ? 'btn-brand' : 'btn-info')} onClick={() => activate(p)}>
                {data?.active.policy === p ? '● ' : ''}{POLICY_NAMES[p]}
              </button>
            ))}
            <span className="note">Politique active : {POLICY_NAMES[data?.active.policy] || '…'} (cliquer pour changer)</span>
            <button className="btn btn-ghost btn-sm" style={{ marginLeft: 'auto' }} onClick={reset}>Remettre les statistiques à zéro</button>
          </div>
        ) : <p className="note">Politique choisie par l’administration : <b style={{ color: 'var(--green)' }}>{POLICY_NAMES[data?.active.policy] || '…'}</b>. Cliquez sur une série de la rangée « À découvrir » pour lui donner une récompense.</p>}
      </section>
      {pol && (
        <section className="panel">
          <div className="run-bar" style={{ marginTop: 0 }}>
            <span className="note">Statistiques de</span>
            <select className="select" value={view} onChange={e => setView(e.target.value)}>{Object.keys(data.policies).map(p => <option key={p} value={p}>{POLICY_NAMES[p]}</option>)}</select>
            <span className="note">{pol.rounds} affichages</span>
            <button className="btn btn-info btn-sm" onClick={load}>Actualiser</button>
          </div>
          <div className="table-wrap" style={{ marginTop: 14 }}>
            <table className="data">
              <thead><tr><th>Série</th><th>N (affichages)</th><th>S (clics)</th><th>Q̂ = S/N</th><th>Indice UCB</th><th>Beta(α, β)</th></tr></thead>
              <tbody>
                {[...pol.arms].sort((a: any, b: any) => b.Q - a.Q || b.N - a.N).map((a: any) => (
                  <tr key={a.id}>
                    <td><button className="algo-tag" style={{ color: '#fff' }} onClick={() => actions.open(a.id)}>{a.title}</button></td>
                    <td>{a.N}</td><td>{a.S}</td><td>{a.Q.toFixed(3)}</td><td>{a.ucb == null ? '∞' : a.ucb.toFixed(3)}</td><td>({a.alpha}, {a.beta})</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
      <section className="panel">
        <h3 style={{ marginTop: 0 }}>Simulation : regret cumulé</h3>
        <p className="note">Bras = films MovieLens populaires ; probabilité de succès réelle = part des notes ≥ 4. Mêmes tirages aléatoires pour toutes les politiques.</p>
        <div className="params" style={{ marginTop: 10 }}>
          {([['horizon', 'Horizon T', 100, 10000, 100], ['runs', 'Répétitions', 1, 100, 1], ['arms', 'Nombre de bras', 2, 20, 1], ['epsilon', 'ε (ε-glouton)', 0, 1, 0.01]] as const).map(([key, label, min, max, step]) => (
            <label key={key} className="param"><span>{label} <span className="val">{cfg[key]}</span></span>
              <input type="range" min={min} max={max} step={step} value={cfg[key]} onChange={e => setCfg({ ...cfg, [key]: Number(e.target.value) })} /></label>
          ))}
        </div>
        <div className="run-bar"><button className="btn btn-brand btn-sm" onClick={simulate} disabled={simBusy}>{simBusy ? 'Simulation…' : 'Simuler'}</button></div>
        {sim && <RegretChart sim={sim} />}
      </section>
    </>
  )
}

function RegretChart({ sim }: { sim: any }) {
  const names = ['greedy', 'epsilon_greedy', 'ucb1', 'thompson']
  const t: number[] = sim.t
  return (
    <div className="two" style={{ marginTop: 18 }}>
      <div>
        <LineChart xs={t} series={names.map((n, i) => ({ name: POLICY_NAMES[n], color: COLORS[i], ys: sim[n].regret }))} xLabel="t" yLabel="regret cumulé" />
      </div>
      <div className="table-wrap">
        <table className="data">
          <thead><tr><th>Film (bras)</th><th>p réel</th>{names.map(n => <th key={n}>{POLICY_NAMES[n]}</th>)}</tr></thead>
          <tbody>{sim.arms.map((a: any, j: number) => <tr key={a.id}><td>{a.title}</td><td>{a.p.toFixed(3)}</td>{names.map(n => <td key={n}>{sim[n].pulls[j]}</td>)}</tr>)}</tbody>
        </table>
        <p className="note">Nombre moyen de tirages de chaque bras.</p>
      </div>
    </div>
  )
}

export function LineChart({ xs, series, xLabel, yLabel }: { xs: number[]; series: { name: string; color: string; ys: number[] }[]; xLabel: string; yLabel: string }) {
  const W = 520, H = 260, L = 50, B = 30, T = 10, R = 10
  const all = series.flatMap(s => s.ys).filter(v => Number.isFinite(v))
  if (!all.length) return null
  const ymin = Math.min(0, ...all), ymax = Math.max(...all) || 1
  const xmin = xs[0], xmax = xs[xs.length - 1] || 1
  const X = (x: number) => L + (W - L - R) * (x - xmin) / Math.max(xmax - xmin, 1e-9)
  const Y = (y: number) => H - B - (H - B - T) * (y - ymin) / Math.max(ymax - ymin, 1e-9)
  const ticks = [0, 0.25, 0.5, 0.75, 1].map(f => ymin + f * (ymax - ymin))
  return (
    <>
      <svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${yLabel} selon ${xLabel}`}>
        {ticks.map((v, i) => <g key={i}><line x1={L} x2={W - R} y1={Y(v)} y2={Y(v)} stroke="rgba(255,255,255,.08)" /><text x={L - 6} y={Y(v) + 4} textAnchor="end">{v >= 100 ? v.toFixed(0) : v.toFixed(3)}</text></g>)}
        <text x={W - R} y={H - 8} textAnchor="end">{xLabel} = {xmax}</text>
        <text x={L} y={H - 8}>{xmin}</text>
        {series.map((s, k) => <polyline key={s.name} fill="none" stroke={s.color} strokeWidth="2" strokeDasharray={DASHES[k % DASHES.length] || undefined} points={s.ys.map((y, i) => `${X(xs[i])},${Y(y)}`).join(' ')} />)}
      </svg>
      <div className="legend">{series.map((s, k) => <span key={s.name}><i style={{ borderTopColor: s.color, borderTopStyle: DASHES[k % DASHES.length] ? (k >= 4 ? 'dotted' : 'dashed') : 'solid' }} />{s.name}</span>)}</div>
    </>
  )
}

export function Training({ onError }: { onError: (m: string) => void }) {
  const [st, setSt] = useState<any>(null)
  const [show, setShow] = useState('mf_sgd')
  useEffect(() => {
    const load = () => api('/lab/status').then(setSt).catch(e => onError(e.message))
    load()
    const t = setInterval(load, 4000)
    return () => clearInterval(t)
  }, [onError])
  if (!st) return null
  const models = Object.entries(st.serving as Record<string, any>)
  const curve: any[] = st.serving[show]?.curve || []
  const keys = curve.length ? Object.keys(curve[0]).filter(k => k !== 'epoch') : []
  return (
    <>
      <section className="panel">
        <div className="run-bar" style={{ marginTop: 0 }}>
          <span>Phase : <b>{st.phase}</b> · {st.ready}/{st.total} modèles prêts · représentation sémantique : <b>{st.embedding}</b></span>
          <button className="btn btn-info btn-sm" style={{ marginLeft: 'auto' }} onClick={() => post('/admin/retrain', {}).then(() => onError('Réentraînement lancé en arrière-plan.')).catch(e => onError(e.message))}>Réentraîner avec les nouvelles interactions</button>
        </div>
        <div className="table-wrap" style={{ marginTop: 14 }}>
          <table className="data">
            <thead><tr><th>Modèle</th><th>État</th><th>Durée</th><th>Dernière valeur</th><th></th></tr></thead>
            <tbody>
              {models.map(([id, m]) => {
                const last = m.curve?.[m.curve.length - 1]
                return (
                  <tr key={id}>
                    <td><StateDot state={m.state} /> {id}</td><td>{m.state}{m.message ? ` — ${m.message}` : ''}</td><td>{m.seconds ? `${m.seconds} s` : '—'}</td>
                    <td>{last ? Object.entries(last).filter(([k]) => k !== 'epoch').map(([k, v]) => `${k} ${v}`).join(' · ') : '—'}</td>
                    <td>{m.curve?.length ? <button className="algo-tag" onClick={() => setShow(id)}>courbe</button> : null}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </section>
      <div className="two">
        <section className="panel">
          <h3 style={{ marginTop: 0 }}>Courbe d’apprentissage : {show}</h3>
          {curve.length ? <LineChart xs={curve.map(c => c.epoch)} series={keys.map((k, i) => ({ name: k, color: COLORS[i], ys: curve.map(c => c[k]) }))} xLabel="époque" yLabel={keys.join(', ')} />
            : <p className="note">Pas encore de courbe pour ce modèle.</p>}
        </section>
        <section className="panel">
          <h3 style={{ marginTop: 0 }}>Journal</h3>
          <div className="log">{(st.log as string[]).map((l, i) => <div key={i}>{l}</div>)}</div>
        </section>
      </div>
    </>
  )
}

export function TrailerCheck() {
  const [state, setState] = useState<{ done: number; total: number; ok: number; blocked: number; running: boolean } | null>(null)
  async function run() {
    const { items } = await api<{ items: { id: string; trailer: string }[] }>('/trailers')
    const s = { done: 0, total: items.length, ok: 0, blocked: 0, running: true }
    setState({ ...s })
    const queue = [...items]
    const box = document.createElement('div')
    box.style.cssText = 'position:fixed;left:0;bottom:0;width:4px;height:4px;overflow:hidden;opacity:0.01;pointer-events:none'
    document.body.appendChild(box)
    const YT = await loadYouTubeApi()
    async function worker() {
      for (let it = queue.shift(); it; it = queue.shift()) {
        const item = it
        const code = await new Promise<number>(resolve => {
          const el = document.createElement('div')
          box.appendChild(el)
          let player: any
          const finish = (c: number) => { clearTimeout(timer); try { player?.destroy() } catch { /* already gone */ } resolve(c) }
          const timer = setTimeout(() => finish(-1), 15000)
          player = new YT.Player(el, { videoId: item.trailer, host: 'https://www.youtube-nocookie.com', width: 160, height: 90,
            playerVars: { autoplay: 1, mute: 1 }, events: { onStateChange: (e: any) => e.data === 1 && finish(0), onError: (e: any) => finish(e.data) } })
        })
        if (code > 0) { s.blocked++; reportTrailer(item.id, code) } else if (code === 0) { s.ok++; reportTrailer(item.id, 0) }
        s.done++
        setState({ ...s })
      }
    }
    await Promise.all([worker(), worker(), worker(), worker()])
    box.remove()
    setState({ ...s, running: false })
  }
  return (
    <section className="panel">
      <h3 style={{ marginTop: 0 }}>Bandes-annonces lisibles depuis ce navigateur</h3>
      <p className="note">Certains studios interdisent la lecture de leurs bandes-annonces hors de YouTube, ou dans certains pays. Ce test lance chaque vidéo,
        sans le son et de façon invisible, dans votre navigateur. Les vidéos refusées ne sont plus mises en avant dans le bandeau d’accueil ; elles restent
        accessibles par un lien « Regarder sur YouTube ». Durée : quelques minutes.</p>
      <div className="run-bar">
        <button className="btn btn-brand btn-sm" disabled={state?.running} onClick={run}>{state?.running ? 'Vérification…' : 'Vérifier les bandes-annonces'}</button>
        {state && <span className="note">{state.done}/{state.total} testées · {state.ok} lisibles · {state.blocked} refusées</span>}
      </div>
      {state?.running && <div className="progress" style={{ marginTop: 12 }}><i style={{ width: `${100 * state.done / Math.max(state.total, 1)}%` }} /></div>}
    </section>
  )
}

export function DataTab() {
  const [d, setD] = useState<any>(null)
  useEffect(() => { api('/lab/dataset').then(setD) }, [])
  if (!d) return null
  const stats: [string, string | number][] = [['Films', d.films], ['Séries', d.series], ['Spectateurs MovieLens', d.movielens_users], ['Profils de l’application', d.app_users],
    ['Notes explicites', d.ratings.toLocaleString('fr')], ['Interactions (notes + implicites)', d.interactions.toLocaleString('fr')], ['Creux de la matrice', `${(100 * d.sparsity).toFixed(2)} %`],
    ['Note moyenne μ', d.mean_rating], ['Titres avec bande-annonce', d.with_trailer], ['Titres avec affiche', d.with_poster]]
  return (
    <>
      <section className="panel"><div className="stats">{stats.map(([l, v]) => <div key={l} className="stat"><span>{l}</span><strong>{v}</strong></div>)}</div></section>
      <TrailerCheck />
      <section className="panel">
        <h3 style={{ marginTop: 0 }}>Sources</h3>
        <ul className="steps">
          <li>Notes : MovieLens ml-latest-small (GroupLens), films ayant au moins 10 notes. Les dates sont décalées pour que la dernière note soit récente (utile aux algorithmes temporels).</li>
          <li>Fiches : Wikidata (titres français, réalisateurs, distribution, pays, durée, saisons) reliées par l’identifiant IMDb de MovieLens.</li>
          <li>Affiches et résumés : Wikipédia (images de l’article, licences variées ; résumé français sinon anglais).</li>
          <li>Bandes-annonces : identifiants YouTube de Wikidata (propriété P1651) qualifiés de bande-annonce ; jamais un film complet.</li>
          <li>Séries : 200 séries les plus présentes sur Wikipédia ; sans notes MovieLens, elles servent de démarrage à froid (contenu, bandits).</li>
        </ul>
        <h3>Découpage pour l’évaluation</h3>
        <p className="note">{d.split.train_ratings.toLocaleString('fr')} interactions d’entraînement · {d.split.test_users} spectateurs avec un futur à prédire, dont {d.split.eval_users} pour l’évaluation et {d.split.ranker_users} pour apprendre les modèles de classement.</p>
      </section>
    </>
  )
}

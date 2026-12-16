import { useCallback, useEffect, useState } from 'react'
import { adminToken, api, post, Profile, Title, years } from './api'
import { Actions, Art, Avatar } from './components'
import { I, Icon } from './icons'
import { Algo, AlgoData, AlgoPanel, Bandits, DataTab, Evaluation, StateDot, Training } from './Lab'

type Page = 'dashboard' | 'content' | 'algorithms' | 'home' | 'training' | 'evaluation' | 'bandits' | 'profiles' | 'data'
const PAGES: [Page, string, string, string][] = [
  ['dashboard', 'Tableau de bord', I.home, 'Pilotage'],
  ['content', 'Contenu', I.films, 'Pilotage'],
  ['home', 'Page d’accueil', I.series, 'Pilotage'],
  ['profiles', 'Profils', I.list, 'Pilotage'],
  ['algorithms', 'Algorithmes', I.lab, 'Recommandation'],
  ['training', 'Entraînement', I.swap, 'Recommandation'],
  ['evaluation', 'Évaluation', I.star, 'Recommandation'],
  ['bandits', 'Bandits', I.dot, 'Recommandation'],
  ['data', 'Données', I.info, 'Recommandation'],
]

function Logo() {
  return <a className="logo" href="/admin" aria-label="Administration CinéLab"><span className="mark">C</span><span>ciné<b>lab</b></span><span className="admin-badge">admin</span></a>
}

export default function Admin() {
  const [logged, setLogged] = useState(!!adminToken.get())
  const [page, setPage] = useState<Page>(() => (PAGES.find(p => p[0] === window.location.hash.slice(1))?.[0]) || 'dashboard')
  const [message, setMessage] = useState('')
  const [editing, setEditing] = useState<string | null>(null)
  const [algo, setAlgo] = useState<string | null>(null)
  useEffect(() => {
    const out = () => setLogged(false)
    window.addEventListener('cinelab-admin-logout', out)
    return () => window.removeEventListener('cinelab-admin-logout', out)
  }, [])
  useEffect(() => { document.title = 'CinéLab · Administration' }, [])
  useEffect(() => {
    if (!message) return
    const t = setTimeout(() => setMessage(''), 5000)
    return () => clearTimeout(t)
  }, [message])
  const go = (p: Page) => { setPage(p); window.history.replaceState(null, '', `#${p}`); window.scrollTo(0, 0) }
  const notify = useCallback((m: string) => setMessage(m), [])
  if (!logged) return <Login onDone={() => setLogged(true)} />
  const actions: Actions = {
    open: id => setEditing(id),
    play: t => t.trailer && window.open(`https://www.youtube.com/watch?v=${t.trailer}`, '_blank', 'noopener'),
    algo: id => { setAlgo(id); go('algorithms') },
  }
  async function logout() {
    await post('/admin/logout', {}).catch(() => undefined)
    adminToken.clear()
    setLogged(false)
  }
  const groups = [...new Set(PAGES.map(p => p[3]))]
  return (
    <div className="shell admin">
      <nav className="side" aria-label="Administration">
        <Logo />
        {groups.map(g => (
          <div className="menu" key={g}>
            <span className="label">{g}</span>
            {PAGES.filter(p => p[3] === g).map(([p, label, icon]) => (
              <button key={p} className={page === p ? 'active' : ''} aria-current={page === p ? 'page' : undefined} onClick={() => go(p)}>
                <Icon s={icon} /><span>{label}</span>
              </button>
            ))}
          </div>
        ))}
        <div className="side-foot">
          <a className="btn btn-ghost btn-sm" href="/" target="_blank" rel="noreferrer">Voir le site {I.next}</a>
          <button className="btn btn-ghost btn-sm" onClick={logout}>Se déconnecter</button>
        </div>
      </nav>
      <main className="main">
        {page === 'dashboard' && <Dashboard go={go} onError={notify} />}
        {page === 'content' && <Content onEdit={setEditing} onError={notify} />}
        {page === 'home' && <HomeRows onError={notify} />}
        {page === 'profiles' && <Profiles onError={notify} />}
        {page === 'algorithms' && <Algorithms selected={algo} setSelected={setAlgo} actions={actions} onError={notify} />}
        {page === 'training' && <><Head eyebrow="Recommandation" title="Entraînement des modèles" text="État des 13 modèles entraînés, courbes d’apprentissage et journal. Le réentraînement intègre toutes les interactions des profils." /><Training onError={notify} /></>}
        {page === 'evaluation' && <EvaluationPage onError={notify} />}
        {page === 'bandits' && <><Head eyebrow="Recommandation" title="Bandits multi-bras" text="Politique qui choisit la rangée « À découvrir : séries », statistiques en direct et simulation du regret." /><Bandits admin actions={actions} onError={notify} /></>}
        {page === 'data' && <><Head eyebrow="Recommandation" title="Données et bandes-annonces" text="Jeu de données, découpage d’évaluation, et vérification des bandes-annonces lisibles depuis ce navigateur." /><DataTab /></>}
      </main>
      {editing && <TitleEditor id={editing} onClose={() => setEditing(null)} onError={notify} />}
      {message && <div className="toast" role="status">{message}</div>}
    </div>
  )
}

function Head({ eyebrow, title, text, children }: { eyebrow: string; title: string; text?: string; children?: React.ReactNode }) {
  return (
    <header className="page-head">
      <div><span className="label">{eyebrow}</span><h1>{title}</h1>{text && <p>{text}</p>}</div>
      {children}
    </header>
  )
}

/* ---------------- login ---------------- */
function Login({ onDone }: { onDone: () => void }) {
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  async function submit(e: React.FormEvent) {
    e.preventDefault()
    setBusy(true); setError('')
    try {
      const r = await post<{ token: string }>('/admin/login', { password })
      adminToken.set(r.token)
      onDone()
    } catch (err) { setError((err as Error).message) } finally { setBusy(false) }
  }
  return (
    <div className="landing">
      <section className="landing-intro">
        <Logo />
        <h1>Espace <em>administration</em>.</h1>
        <p>Gérez le catalogue (fiches, affiches, bandes-annonces, titres retirés ou mis en avant), composez la page d’accueil,
          activez et réglez les algorithmes de recommandation, entraînez et évaluez les modèles.</p>
        <p><a href="/">{I.prev} Retour au site des spectateurs</a></p>
      </section>
      <section className="landing-pick">
        <span className="label">Accès réservé</span>
        <h2>Connexion administrateur</h2>
        <form className="login" onSubmit={submit}>
          <label className="field"><span>Mot de passe</span>
            <input type="password" value={password} onChange={e => setPassword(e.target.value)} autoComplete="current-password" autoFocus required />
          </label>
          {error && <p className="warn">{error}</p>}
          <button className="btn btn-brand" disabled={busy || !password}>{busy ? 'Vérification…' : 'Se connecter'} {I.next}</button>
          <p className="note">Le mot de passe est défini par la variable <code>CINELAB_ADMIN_PASSWORD</code> du fichier compose.yaml. La session dure 12 heures dans cet onglet.</p>
        </form>
      </section>
    </div>
  )
}

/* ---------------- dashboard ---------------- */
const EVENT_LABELS: Record<string, string> = { open: 'fiche ouverte', play: 'bande-annonce', list_add: 'ajout à la liste', bandit_click: 'clic bandit', bandit_impression: 'affichage bandit' }

function Dashboard({ go, onError }: { go: (p: Page) => void; onError: (m: string) => void }) {
  const [d, setD] = useState<any>(null)
  useEffect(() => {
    let alive = true
    let timer: ReturnType<typeof setTimeout>
    const load = () => api('/admin/overview').then(x => { if (alive) { setD(x); timer = setTimeout(load, 15000) } }).catch(e => onError(e.message))
    load()
    return () => { alive = false; clearTimeout(timer) }
  }, [onError])
  if (!d) return <p className="empty">Chargement…</p>
  const week = d.activity.week || {}
  const cards: [string, string | number, string, Page][] = [
    ['Titres au catalogue', d.catalog.films + d.catalog.series, `${d.catalog.films} films · ${d.catalog.series} séries`, 'content'],
    ['Titres retirés', d.catalog.hidden, `${d.catalog.edited} fiches modifiées · ${d.catalog.featured} mis en avant`, 'content'],
    ['Algorithmes actifs', d.algorithms.total - d.algorithms.disabled, `${d.algorithms.disabled} désactivés · ${d.algorithms.tuned} réglés`, 'algorithms'],
    ['Modèles prêts', `${d.training.ready}/${d.training.total}`, d.training.phase, 'training'],
    ['Rangées d’accueil', `${d.home_rows.enabled}/${d.home_rows.total}`, 'actives', 'home'],
    ['Profils', d.profiles.total, `${d.profiles.movielens} MovieLens · ${d.profiles.total - d.profiles.movielens} créés`, 'profiles'],
  ]
  return (
    <>
      <Head eyebrow="Administration" title="Tableau de bord" text="Vue d’ensemble du catalogue, des algorithmes et de l’activité des spectateurs." />
      <div className="kpis">
        {cards.map(([label, value, sub, page]) => (
          <button key={label} className="kpi" onClick={() => go(page)}>
            <span>{label}</span><strong>{value}</strong><small>{sub}</small>
          </button>
        ))}
      </div>
      <div className="two">
        <section className="panel">
          <h3 style={{ marginTop: 0 }}>Activité des 7 derniers jours</h3>
          <div className="stats">
            {['open', 'play', 'list_add', 'bandit_click'].map(t => <div key={t} className="stat"><span>{EVENT_LABELS[t]}</span><strong>{week[t] || 0}</strong></div>)}
          </div>
          <h3>Signaux à surveiller</h3>
          <ul className="checklist">
            <li><b>{d.catalog.blocked_trailers}</b> bandes-annonces refusées par YouTube dans ce pays <button className="linkish" onClick={() => go('content')}>voir</button></li>
            <li><b>{d.catalog.no_trailer}</b> titres sans bande-annonce · <b>{d.catalog.no_poster}</b> sans affiche</li>
            <li>Bandit actif : <b>{d.bandit_policy.policy}</b> <button className="linkish" onClick={() => go('bandits')}>régler</button></li>
            <li>Dernière évaluation : {d.evaluation.best ? <><b>{d.evaluation.best.name}</b> en tête (NDCG@{d.evaluation.k} = {d.evaluation.best.ndcg.toFixed(3)})</> : 'aucune'} <button className="linkish" onClick={() => go('evaluation')}>ouvrir</button></li>
          </ul>
        </section>
        <section className="panel">
          <h3 style={{ marginTop: 0 }}>Dernières interactions</h3>
          {d.recent.length === 0 ? <p className="note">Aucune interaction pour le moment.</p> : (
            <div className="table-wrap" style={{ maxHeight: 420 }}>
              <table className="data left">
                <thead><tr><th>Quand</th><th>Profil</th><th>Action</th><th>Titre</th></tr></thead>
                <tbody>{d.recent.map((e: any, i: number) => (
                  <tr key={i}><td>{new Date(e.ts * 1000).toLocaleString('fr-FR', { day: '2-digit', month: '2-digit', hour: '2-digit', minute: '2-digit' })}</td>
                    <td>{e.profile}</td><td>{EVENT_LABELS[e.type] || e.type}</td><td>{e.title || '—'}</td></tr>
                ))}</tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </>
  )
}

/* ---------------- content ---------------- */
type AdminTitle = Title & { hidden: boolean; edited: boolean; featured: boolean; blocked: boolean; ratings: number; sitelinks: number }
const STATUSES: [string, string][] = [['all', 'Tous'], ['featured', 'Sélection de la rédaction'], ['hidden', 'Retirés'], ['edited', 'Modifiés'],
  ['blocked', 'Bande-annonce bloquée'], ['no_trailer', 'Sans bande-annonce'], ['no_poster', 'Sans affiche']]
const PAGE_SIZE = 30

function Content({ onEdit, onError }: { onEdit: (id: string) => void; onError: (m: string) => void }) {
  const [q, setQ] = useState('')
  const [kind, setKind] = useState('')
  const [status, setStatus] = useState('all')
  const [offset, setOffset] = useState(0)
  const [data, setData] = useState<{ total: number; items: AdminTitle[] } | null>(null)
  const [version, setVersion] = useState(0)
  useEffect(() => { setOffset(0) }, [q, kind, status])
  useEffect(() => {
    const t = setTimeout(() => {
      const params = new URLSearchParams({ q, status, offset: String(offset), limit: String(PAGE_SIZE), ...(kind ? { kind } : {}) })
      api(`/admin/titles?${params}`).then(setData).catch(e => onError(e.message))
    }, 200)
    return () => clearTimeout(t)
  }, [q, kind, status, offset, version, onError])
  useEffect(() => {
    const refresh = () => setVersion(v => v + 1)
    window.addEventListener('cinelab-title-saved', refresh)
    return () => window.removeEventListener('cinelab-title-saved', refresh)
  }, [])
  async function flag(t: AdminTitle, what: 'hidden' | 'featured', value: boolean) {
    try { await post(`/admin/titles/${t.id}/${what}`, { value }, 'PUT'); setVersion(v => v + 1) } catch (e) { onError((e as Error).message) }
  }
  async function move(index: number, dir: number) {
    if (!data) return
    const ids = data.items.map(t => t.id)
    const j = index + dir
    if (j < 0 || j >= ids.length) return
    ;[ids[index], ids[j]] = [ids[j], ids[index]]
    try { await post('/admin/featured', { ids }, 'PUT'); setVersion(v => v + 1) } catch (e) { onError((e as Error).message) }
  }
  return (
    <>
      <Head eyebrow="Pilotage" title="Contenu" text="Modifiez les fiches, retirez un titre de toutes les recommandations, ou ajoutez-le à la sélection de la rédaction (rangée dédiée et bandeau « À la une »)." />
      <div className="toolbar">
        <label className="side-search grow"><Icon s={I.search} /><input value={q} onChange={e => setQ(e.target.value)} placeholder="Rechercher un titre (français ou original) ou un identifiant" aria-label="Rechercher" /></label>
        <select className="select" value={kind} onChange={e => setKind(e.target.value)} aria-label="Type"><option value="">Films et séries</option><option value="film">Films</option><option value="serie">Séries</option></select>
      </div>
      <div className="chips" style={{ margin: '14px 0 20px' }} role="group" aria-label="Filtre">
        {STATUSES.map(([s, l]) => <button key={s} className={'chip' + (status === s ? ' on' : '')} onClick={() => setStatus(s)}>{l}</button>)}
      </div>
      {status === 'featured' && <p className="note">Ordre d’affichage de la sélection : utilisez les flèches. Le premier titre lisible devient le bandeau « À la une ».</p>}
      {!data ? <p className="empty">Chargement…</p> : (
        <section className="panel flush">
          <div className="table-wrap" style={{ maxHeight: 'none' }}>
            <table className="data left titles">
              <thead><tr><th></th><th>Titre</th><th>Type</th><th>Notes</th><th>État</th><th style={{ textAlign: 'right' }}>Actions</th></tr></thead>
              <tbody>
                {data.items.map((t, i) => (
                  <tr key={t.id} className={t.hidden ? 'muted' : ''}>
                    <td><span className="thumb"><Art t={t} /></span></td>
                    <td><button className="title-link" onClick={() => onEdit(t.id)}><b>{t.title}</b></button><small>{years(t)} · {t.genres_fr.slice(0, 2).join(', ')} · {t.id}</small></td>
                    <td>{t.kind === 'film' ? 'Film' : 'Série'}</td>
                    <td>{t.ratings}</td>
                    <td className="flags">
                      {t.featured && <span className="pill brand">à la une</span>}
                      {t.hidden && <span className="pill white">retiré</span>}
                      {t.edited && <span className="pill">modifié</span>}
                      {!t.trailer && <span className="pill">sans vidéo</span>}
                      {t.blocked && <span className="pill">vidéo bloquée</span>}
                      {!t.poster && <span className="pill">sans affiche</span>}
                    </td>
                    <td className="row-actions-cell">
                      {status === 'featured' && <>
                        <button className="icon-btn" onClick={() => move(i, -1)} disabled={i === 0} aria-label="Monter">▲</button>
                        <button className="icon-btn" onClick={() => move(i, 1)} disabled={i === data.items.length - 1} aria-label="Descendre">▼</button>
                      </>}
                      <button className={'btn btn-sm ' + (t.featured ? 'btn-brand' : 'btn-ghost')} onClick={() => flag(t, 'featured', !t.featured)} title="Sélection de la rédaction">{t.featured ? I.star : I.list} Une</button>
                      <button className="btn btn-sm btn-ghost" onClick={() => flag(t, 'hidden', !t.hidden)}>{t.hidden ? 'Rétablir' : 'Retirer'}</button>
                      <button className="btn btn-sm btn-ghost" onClick={() => onEdit(t.id)}>Modifier</button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {data.items.length === 0 && <p className="empty" style={{ padding: 20 }}>Aucun titre.</p>}
          <div className="pager">
            <span className="note">{data.total ? `${offset + 1}–${Math.min(offset + PAGE_SIZE, data.total)} sur ${data.total}` : '0 titre'}</span>
            <button className="icon-btn" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))} aria-label="Page précédente">{I.prev}</button>
            <button className="icon-btn" disabled={offset + PAGE_SIZE >= data.total} onClick={() => setOffset(offset + PAGE_SIZE)} aria-label="Page suivante">{I.next}</button>
          </div>
        </section>
      )}
    </>
  )
}

type EditableTitle = AdminTitle & { overview_fr: string; overview_en: string; directors: string[]; cast: string[]; wiki_fr: string | null; wiki_en: string | null
  original: { title: string; overview_fr: string; trailer: string | null; poster: string | null; image: string | null } }

function TitleEditor({ id, onClose, onError }: { id: string; onClose: () => void; onError: (m: string) => void }) {
  const [t, setT] = useState<EditableTitle | null>(null)
  const [form, setForm] = useState({ title: '', overview_fr: '', trailer: '', poster: '', image: '' })
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const fill = (x: EditableTitle) => { setT(x); setForm({ title: x.title, overview_fr: x.overview_fr || '', trailer: x.trailer || '', poster: x.poster || '', image: x.image || '' }) }
  useEffect(() => { api<EditableTitle>(`/admin/titles/${id}`).then(fill).catch(e => onError(e.message)) }, [id, onError])
  useEffect(() => {
    const key = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [onClose])
  const changed = t && (Object.keys(form) as (keyof typeof form)[]).filter(k => form[k] !== ((t as any)[k] || ''))
  async function save() {
    if (!t || !changed?.length) return
    setBusy(true); setError('')
    try {
      fill(await post<EditableTitle>(`/admin/titles/${id}`, Object.fromEntries(changed.map(k => [k, form[k]])), 'PATCH'))
      window.dispatchEvent(new Event('cinelab-title-saved'))
      onError('Fiche enregistrée.')
    } catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }
  async function reset() {
    if (!confirm('Revenir à la fiche d’origine (Wikidata / Wikipédia) ?')) return
    try { fill(await post<EditableTitle>(`/admin/titles/${id}/reset`, {})); window.dispatchEvent(new Event('cinelab-title-saved')) } catch (e) { setError((e as Error).message) }
  }
  const trailerId = (form.trailer.match(/(?:v=|youtu\.be\/|embed\/|shorts\/)([A-Za-z0-9_-]{11})/)?.[1]) || (/^[A-Za-z0-9_-]{11}$/.test(form.trailer) ? form.trailer : null)
  return (
    <div className="scrim" onMouseDown={e => e.target === e.currentTarget && onClose()}>
      <aside className="drawer" role="dialog" aria-modal="true" aria-label="Modifier la fiche">
        <div className="drawer-top">
          <span className="label">Modifier la fiche · {id}</span>
          <button className="icon-btn" onClick={onClose} aria-label="Fermer">{I.close}</button>
        </div>
        {!t ? <p className="empty" style={{ padding: 24 }}>Chargement…</p> : (
          <div className="drawer-body">
            <div className="edit-preview">
              <span className="thumb">{form.poster ? <img src={form.poster} alt="" referrerPolicy="no-referrer" /> : <div className="placeholder" />}</span>
              <div>
                <h2>{form.title || '—'}</h2>
                <div className="facts-line"><span>{t.kind === 'film' ? 'Film' : 'Série'}</span>{years(t) && <span>{years(t)}</span>}<span>{t.ratings} notes</span></div>
                <div className="chips" style={{ marginTop: 10 }}>
                  {t.featured && <span className="pill brand">à la une</span>}{t.hidden && <span className="pill white">retiré</span>}{t.edited && <span className="pill">modifié</span>}
                </div>
                <p className="note">{t.directors.slice(0, 2).join(', ')}{t.wiki_fr && <> · <a href={t.wiki_fr} target="_blank" rel="noreferrer">Wikipédia</a></>}</p>
              </div>
            </div>
            <label className="field"><span>Titre affiché</span><input type="text" value={form.title} maxLength={200} onChange={e => setForm({ ...form, title: e.target.value })} />
              {t.original.title !== form.title && <small className="orig">Origine : {t.original.title}</small>}</label>
            <label className="field"><span>Résumé (français)</span>
              <textarea rows={7} value={form.overview_fr} maxLength={6000} onChange={e => setForm({ ...form, overview_fr: e.target.value })} placeholder={t.overview_en ? 'Vide : le résumé anglais est affiché' : ''} />
              <small className="orig">Le texte modifié sert aussi aux algorithmes de contenu (TF-IDF, plongements) au prochain démarrage du serveur.</small></label>
            <label className="field"><span>Bande-annonce YouTube (lien ou identifiant)</span><input type="text" value={form.trailer} onChange={e => setForm({ ...form, trailer: e.target.value })} placeholder="https://www.youtube.com/watch?v=…" />
              {form.trailer && !trailerId && <small className="warn">Lien YouTube non reconnu.</small>}
              {trailerId && <a className="yt-preview" href={`https://www.youtube.com/watch?v=${trailerId}`} target="_blank" rel="noreferrer"><img src={`https://i.ytimg.com/vi/${trailerId}/hqdefault.jpg`} alt="Aperçu de la vidéo" referrerPolicy="no-referrer" /><span>{I.play} Ouvrir sur YouTube</span></a>}
              {t.blocked && <small className="orig">Cette vidéo est refusée en lecture intégrée dans ce pays : remplacez-la pour qu’elle revienne dans le bandeau.</small>}</label>
            <label className="field"><span>Affiche (adresse https)</span><input type="text" value={form.poster} onChange={e => setForm({ ...form, poster: e.target.value })} /></label>
            <label className="field"><span>Image large (adresse https, facultative)</span><input type="text" value={form.image} onChange={e => setForm({ ...form, image: e.target.value })} /></label>
            {error && <p className="warn">{error}</p>}
            <div className="actions">
              <button className="btn btn-brand" onClick={save} disabled={busy || !changed?.length}>{busy ? 'Enregistrement…' : `Enregistrer${changed?.length ? ` (${changed.length})` : ''}`}</button>
              {t.edited && <button className="btn btn-ghost" onClick={reset}>Revenir à l’origine</button>}
              <button className="btn btn-ghost" onClick={onClose}>Fermer</button>
            </div>
          </div>
        )}
      </aside>
    </div>
  )
}

/* ---------------- algorithms ---------------- */
type AdminAlgo = { id: string; name: string; chapter: number; family: string; kind: string; model: string | null; simplified: boolean; enabled: boolean
  params: Algo['params']; values: Record<string, number | string>; tuned: string[]; model_status: { state: string } | null; used_in: string[] }

function Algorithms({ selected, setSelected, actions, onError }: { selected: string | null; setSelected: (id: string | null) => void; actions: Actions; onError: (m: string) => void }) {
  const [admin, setAdmin] = useState<{ chapters: { id: number; title: string }[]; algorithms: AdminAlgo[] } | null>(null)
  const [lab, setLab] = useState<AlgoData | null>(null)
  const [profiles, setProfiles] = useState<Profile[]>([])
  const load = useCallback(() => {
    api('/admin/algorithms').then(setAdmin).catch(e => onError(e.message))
    api<AlgoData>('/lab/algorithms').then(setLab).catch(e => onError(e.message))
  }, [onError])
  useEffect(() => { load(); api<Profile[]>('/profiles').then(setProfiles) }, [load])
  async function toggle(a: AdminAlgo) {
    try { await post(`/admin/algorithms/${a.id}`, { enabled: !a.enabled, params: Object.fromEntries(a.tuned.map(k => [k, a.values[k]])) }, 'PUT'); load() }
    catch (e) { onError((e as Error).message) }
  }
  if (!admin || !lab) return <p className="empty">Chargement…</p>
  const current = admin.algorithms.find(a => a.id === selected)
  const described = lab.algorithms.find(a => a.id === selected)
  if (current && described) {
    return <AlgoConfig key={current.id} a={current} described={described} profiles={profiles} actions={actions} onBack={() => setSelected(null)} onSaved={load} onError={onError} />
  }
  const enabled = admin.algorithms.filter(a => a.enabled).length
  return (
    <>
      <Head eyebrow="Recommandation" title="Algorithmes" text="Activez ou désactivez chaque algorithme pour la plateforme (accueil et Lab des spectateurs), réglez ses paramètres par défaut et testez-le.">
        <span className="note">{enabled}/{admin.algorithms.length} actifs</span>
      </Head>
      {admin.chapters.map(c => {
        const list = admin.algorithms.filter(a => a.chapter === c.id)
        if (!list.length) return null
        return (
          <section key={c.id} className="panel flush">
            <h3 className="panel-title"><span className="num">ch.{String(c.id).padStart(2, '0')}</span>{c.title}</h3>
            <table className="data left">
              <thead><tr><th style={{ width: 70 }}>Actif</th><th>Algorithme</th><th>Modèle</th><th>Utilisé dans</th><th></th></tr></thead>
              <tbody>
                {list.map(a => (
                  <tr key={a.id} className={a.enabled ? '' : 'muted'}>
                    <td><Switch on={a.enabled} onChange={() => toggle(a)} label={`Activer ${a.name}`} /></td>
                    <td><button className="title-link" onClick={() => setSelected(a.id)}><b>{a.name}</b></button>
                      <small>{a.family}{a.simplified ? ' · version simplifiée' : ''}{a.kind === 'bandit' ? ' · bandit' : ''}{a.tuned.length ? ` · réglé : ${a.tuned.join(', ')}` : ''}</small></td>
                    <td>{a.model ? <><StateDot state={a.model_status?.state} /> {a.model_status?.state || 'en attente'}</> : '—'}</td>
                    <td className="used">{a.used_in.length ? a.used_in.map(u => <span key={u} className="pill brand">{u}</span>) : <span className="note">Lab seulement</span>}</td>
                    <td style={{ textAlign: 'right' }}><button className="btn btn-ghost btn-sm" onClick={() => setSelected(a.id)}>Régler et tester {I.next}</button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        )
      })}
    </>
  )
}

function Switch({ on, onChange, label }: { on: boolean; onChange: () => void; label: string }) {
  return <button className={'switch' + (on ? ' on' : '')} role="switch" aria-checked={on} aria-label={label} onClick={onChange}><i /></button>
}

function AlgoConfig({ a, described, profiles, actions, onBack, onSaved, onError }: {
  a: AdminAlgo; described: Algo; profiles: Profile[]; actions: Actions; onBack: () => void; onSaved: () => void; onError: (m: string) => void
}) {
  const [values, setValues] = useState(a.values)
  const [enabled, setEnabled] = useState(a.enabled)
  const [busy, setBusy] = useState(false)
  const [version, setVersion] = useState(0)
  const defaults = Object.fromEntries(Object.entries(a.params).map(([k, p]) => [k, p.default]))
  const dirty = enabled !== a.enabled || Object.keys(values).some(k => values[k] !== a.values[k])
  async function save(params = values) {
    setBusy(true)
    try {
      const r = await post(`/admin/algorithms/${a.id}`, { enabled, params }, 'PUT')
      setValues(r.values); onSaved(); setVersion(v => v + 1)
      onError('Réglages enregistrés : ils s’appliquent à l’accueil et au Lab des spectateurs.')
    } catch (e) { onError((e as Error).message) } finally { setBusy(false) }
  }
  const profile = profiles[0]
  return (
    <>
      <button className="linkish" onClick={onBack}>{I.prev} Tous les algorithmes</button>
      <Head eyebrow={`Chapitre ${a.chapter} · ${a.family}`} title={a.name}>
        <label className="switch-label"><Switch on={enabled} onChange={() => setEnabled(!enabled)} label="Activer" /> {enabled ? 'Actif sur la plateforme' : 'Désactivé'}</label>
      </Head>
      <section className="panel">
        <h3 style={{ marginTop: 0 }}>Réglages par défaut de la plateforme</h3>
        {a.used_in.length > 0 && <p className="note">Utilisé par : {a.used_in.join(' · ')}</p>}
        {Object.keys(a.params).length === 0 ? <p className="note">Cet algorithme n’a pas de paramètre réglable.</p> : (
          <div className="params">
            {Object.entries(a.params).map(([k, p]) => (
              <label key={k} className="param">
                <span>{p.label} <span className="val">{String(values[k])}{values[k] !== p.default ? ` (défaut ${p.default})` : ''}</span></span>
                {p.choices
                  ? <select value={String(values[k])} onChange={e => setValues({ ...values, [k]: e.target.value })}>{p.choices.map(c => <option key={c}>{c}</option>)}</select>
                  : <input type="range" min={p.min} max={p.max} step={p.step} value={Number(values[k])} onChange={e => setValues({ ...values, [k]: Number(e.target.value) })} />}
                {p.help && <small>{p.help}</small>}
              </label>
            ))}
          </div>
        )}
        <div className="run-bar">
          <button className="btn btn-brand btn-sm" disabled={!dirty || busy} onClick={() => save()}>{busy ? 'Enregistrement…' : 'Enregistrer'}</button>
          <button className="btn btn-ghost btn-sm" disabled={busy} onClick={() => { setValues(defaults); save(defaults) }}>Valeurs du cours</button>
          {!enabled && a.used_in.length > 0 && <span className="warn">Désactivé, il disparaît de : {a.used_in.join(', ')}.</span>}
        </div>
      </section>
      {described.kind !== 'bandit' && profile && (
        <AlgoPanel key={version} algo={{ ...described, params: Object.fromEntries(Object.entries(described.params).map(([k, p]) => [k, { ...p, default: values[k] ?? p.default }])) }}
          profile={profile} profiles={profiles} actions={actions} />
      )}
    </>
  )
}

/* ---------------- home page rows ---------------- */
type RowCfg = { id: string; title: string; type: string; algo: string | null; enabled: boolean; default_title: string; default_algo: string | null }

function HomeRows({ onError }: { onError: (m: string) => void }) {
  const [data, setData] = useState<{ rows: RowCfg[]; types: Record<string, string>; algorithms: { id: string; name: string; chapter: number }[] } | null>(null)
  const [rows, setRows] = useState<RowCfg[]>([])
  const [busy, setBusy] = useState(false)
  const load = useCallback((d: any) => { setData(d); setRows(d.rows) }, [])
  useEffect(() => { api('/admin/home-rows').then(load).catch(e => onError(e.message)) }, [load, onError])
  if (!data) return <p className="empty">Chargement…</p>
  const dirty = JSON.stringify(rows) !== JSON.stringify(data.rows)
  const set = (i: number, patch: Partial<RowCfg>) => setRows(rows.map((r, j) => j === i ? { ...r, ...patch } : r))
  const move = (i: number, dir: number) => {
    const j = i + dir
    if (j < 0 || j >= rows.length) return
    const next = [...rows]
    ;[next[i], next[j]] = [next[j], next[i]]
    setRows(next)
  }
  async function save() {
    setBusy(true)
    try { load(await post('/admin/home-rows', rows.map(r => ({ id: r.id, title: r.title, algo: r.algo, enabled: r.enabled })), 'PUT')); onError('Page d’accueil enregistrée.') }
    catch (e) { onError((e as Error).message) } finally { setBusy(false) }
  }
  async function reset() {
    if (!confirm('Revenir à la composition d’origine de la page d’accueil ?')) return
    try { load(await api('/admin/home-rows', { method: 'DELETE' })) } catch (e) { onError((e as Error).message) }
  }
  return (
    <>
      <Head eyebrow="Pilotage" title="Page d’accueil" text="Ordre, titre et algorithme de chaque rangée de l’accueil des spectateurs. « Ma liste » s’insère toujours en deuxième position quand elle n’est pas vide.">
        <div className="actions">
          <button className="btn btn-ghost btn-sm" onClick={reset}>Composition d’origine</button>
          <button className="btn btn-brand btn-sm" disabled={!dirty || busy} onClick={save}>{busy ? 'Enregistrement…' : 'Enregistrer'}</button>
        </div>
      </Head>
      <div className="row-editor">
        {rows.map((r, i) => (
          <section key={r.id} className={'panel row-card' + (r.enabled ? '' : ' muted')}>
            <div className="order">
              <span className="num">{String(i + 1).padStart(2, '0')}</span>
              <button className="icon-btn" onClick={() => move(i, -1)} disabled={i === 0} aria-label="Monter">▲</button>
              <button className="icon-btn" onClick={() => move(i, 1)} disabled={i === rows.length - 1} aria-label="Descendre">▼</button>
            </div>
            <div className="row-fields">
              <input type="text" className="inline-input" value={r.title} maxLength={120} onChange={e => set(i, { title: e.target.value })} aria-label="Titre de la rangée" />
              <small>{data.types[r.type]}{r.title.includes('{') ? ' · {title} et {genre} sont remplacés automatiquement' : ''}</small>
            </div>
            {(r.type === 'algo' || r.type === 'genres') ? (
              <select className="select" value={r.algo || ''} onChange={e => set(i, { algo: e.target.value })} aria-label="Algorithme">
                {data.algorithms.filter(a => r.type === 'algo' || a.id !== 'auto').map(a => <option key={a.id} value={a.id}>{a.id === 'auto' ? a.name : `ch.${String(a.chapter).padStart(2, '0')} · ${a.name}`}</option>)}
              </select>
            ) : <span className="note fixed-algo">{r.type === 'editorial' ? 'Sélection manuelle' : r.type === 'bandit' ? 'Bandit' : 'Co-occurrences'}</span>}
            <Switch on={r.enabled} onChange={() => set(i, { enabled: !r.enabled })} label={`Afficher ${r.title}`} />
          </section>
        ))}
      </div>
    </>
  )
}

/* ---------------- evaluation ---------------- */
function EvaluationPage({ onError }: { onError: (m: string) => void }) {
  const [lab, setLab] = useState<AlgoData | null>(null)
  useEffect(() => { api<AlgoData>('/lab/algorithms').then(setLab).catch(e => onError(e.message)) }, [onError])
  return (
    <>
      <Head eyebrow="Recommandation" title="Évaluation hors ligne" text="Lancez la comparaison des algorithmes ; le dernier résultat est publié dans l’onglet « Classement » du Lab des spectateurs." />
      {lab && <Evaluation canRun algos={lab.algorithms.filter(a => a.kind === 'ranking')} onError={onError} />}
    </>
  )
}

/* ---------------- profiles ---------------- */
type AdminProfile = Profile & { ratings_app: number; events: number; list: number; created_at: number }

function Profiles({ onError }: { onError: (m: string) => void }) {
  const [list, setList] = useState<AdminProfile[] | null>(null)
  const load = useCallback(() => api<AdminProfile[]>('/admin/profiles').then(setList).catch(e => onError(e.message)), [onError])
  useEffect(() => { load() }, [load])
  async function reset(p: AdminProfile) {
    if (!confirm(`Effacer l’historique de « ${p.name} » dans l’application (avis, bandes-annonces, liste) ? ${p.movielens ? 'Ses notes MovieLens d’origine sont conservées. ' : ''}Action définitive.`)) return
    try { await post(`/admin/profiles/${p.id}/reset`, {}); load(); onError('Historique effacé.') } catch (e) { onError((e as Error).message) }
  }
  async function remove(p: AdminProfile) {
    if (!confirm(`Supprimer définitivement le profil « ${p.name} » et tout son historique ?`)) return
    try { await api(`/admin/profiles/${p.id}`, { method: 'DELETE' }); load() } catch (e) { onError((e as Error).message) }
  }
  return (
    <>
      <Head eyebrow="Pilotage" title="Profils" text="Les spectateurs de la plateforme. Les quatre profils MovieLens sont des démonstrations : on peut effacer ce qu’ils ont fait dans l’application, pas les supprimer." />
      {!list ? <p className="empty">Chargement…</p> : (
        <section className="panel flush">
          <table className="data left">
            <thead><tr><th>Profil</th><th>Type</th><th>Titres connus</th><th>Avis dans l’app</th><th>Interactions</th><th>Ma liste</th><th>Créé le</th><th></th></tr></thead>
            <tbody>
              {list.map(p => (
                <tr key={p.id}>
                  <td><span className="who-cell"><Avatar color={p.avatar} name={p.name} size={30} /><span><b>{p.name}</b><small>{p.genres_fr.join(', ') || 'aucun genre déclaré'}</small></span></span></td>
                  <td>{p.movielens ? 'MovieLens' : 'Créé dans l’app'}</td>
                  <td>{p.history}</td><td>{p.ratings_app}</td><td>{p.events}</td><td>{p.list}</td>
                  <td>{new Date(p.created_at * 1000).toLocaleDateString('fr-FR')}</td>
                  <td className="row-actions-cell">
                    <button className="btn btn-ghost btn-sm" onClick={() => reset(p)} disabled={!p.ratings_app && !p.events && !p.list}>Effacer l’historique</button>
                    {!p.movielens && <button className="btn btn-ghost btn-sm" onClick={() => remove(p)}>Supprimer</button>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </>
  )
}

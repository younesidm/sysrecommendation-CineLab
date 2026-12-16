import { useEffect, useRef, useState } from 'react'
import { api, Home, post, Profile, Title } from './api'
import { Actions, Avatar, Drawer, Grid, Player, Section, Spotlight } from './components'
import { I, Icon } from './icons'
import Lab from './Lab'

type Page = 'home' | 'films' | 'series' | 'list' | 'search' | 'lab'
type Genre = { id: string; label: string; count: number }
type Status = { phase: string; ready: number; total: number }
const AVATARS = ['green', 'blue', 'amber', 'pink', 'violet', 'teal', 'red', 'slate']

function Logo({ onClick }: { onClick?: () => void }) {
  return <button className="logo" onClick={onClick} aria-label="CinéLab, accueil"><span className="mark">C</span><span>ciné<b>lab</b></span></button>
}

export default function App() {
  const [profiles, setProfiles] = useState<Profile[] | null>(null)
  const [profile, setProfile] = useState<Profile | null>(null)
  const [editing, setEditing] = useState<Profile | 'new' | null>(null)
  const [genres, setGenres] = useState<Genre[]>([])
  const [page, setPage] = useState<Page>('home')
  const [labAlgo, setLabAlgo] = useState<string | null>(null)
  const [query, setQuery] = useState('')
  const [drawer, setDrawer] = useState<string | null>(null)
  const [playing, setPlaying] = useState<Title | null>(null)
  const [version, setVersion] = useState(0)
  const [error, setError] = useState('')

  const loadProfiles = () => api<Profile[]>('/profiles').then(setProfiles).catch(e => setError(e.message))
  useEffect(() => {
    // The API may still be starting (catalogue, embeddings): retry quietly until it answers
    let alive = true
    let timer: ReturnType<typeof setTimeout>
    const boot = () => Promise.all([api<Profile[]>('/profiles'), api<Genre[]>('/genres')])
      .then(([p, g]) => { if (alive) { setProfiles(p); setGenres(g) } })
      .catch(() => { if (alive) timer = setTimeout(boot, 3000) })
    boot()
    return () => { alive = false; clearTimeout(timer) }
  }, [])
  useEffect(() => {
    if (!error) return
    const t = setTimeout(() => setError(''), 6000)
    return () => clearTimeout(t)
  }, [error])

  const actions: Actions = {
    open: (id, context) => {
      if (profile && context?.policy) post('/event', { profile: profile.id, item: id, type: 'bandit_click', policy: context.policy }).catch(() => undefined)
      setDrawer(id)
    },
    play: (t, context) => {
      if (profile) {
        if (context?.policy) post('/event', { profile: profile.id, item: t.id, type: 'bandit_click', policy: context.policy }).catch(() => undefined)
        if (t.trailer) post('/event', { profile: profile.id, item: t.id, type: 'play' }).then(() => setVersion(v => v + 1)).catch(() => undefined)
      }
      setPlaying(t)
    },
    algo: id => { setDrawer(null); setLabAlgo(id); go('lab') },
  }
  const go = (p: Page) => { setPage(p); window.scrollTo(0, 0) }

  if (editing) {
    return <ProfileEditor genres={genres} profile={editing === 'new' ? null : editing} onError={setError}
      onDone={async p => { const wasNew = editing === 'new'; setEditing(null); await loadProfiles(); if (p && wasNew) { setProfile(p); go('home') } }} />
  }
  if (!profile) {
    return <Landing profiles={profiles} onPick={p => { setProfile(p); go('home') }} onNew={() => setEditing('new')} onEdit={setEditing} error={error} onError={setError} />
  }

  return (
    <div className="shell">
      <Sidebar page={page} go={go} profile={profile} query={query}
        setQuery={q => { setQuery(q); if (q) go('search') }} leave={() => { setProfile(null); setDrawer(null); loadProfiles() }} />
      <main className="main">
        {page === 'home' && <HomePage key={`h${profile.id}`} profile={profile} kind={null} version={version} actions={actions} onError={setError} />}
        {page === 'films' && <KindPage key={`f${profile.id}`} profile={profile} kind="film" genres={genres} version={version} actions={actions} onError={setError} />}
        {page === 'series' && <KindPage key={`s${profile.id}`} profile={profile} kind="serie" genres={genres} version={version} actions={actions} onError={setError} />}
        {page === 'list' && <ListPage profile={profile} version={version} actions={actions} />}
        {page === 'search' && <SearchPage query={query} actions={actions} />}
        {page === 'lab' && <Lab profile={profile} profiles={profiles || []} selected={labAlgo} setSelected={setLabAlgo} actions={actions} onError={setError} />}
        <footer className="foot">
          CinéLab · projet pédagogique de systèmes de recommandation. Notes : MovieLens (GroupLens, ml-latest-small).
          Fiches, affiches et résumés : Wikidata et Wikipédia. Bandes-annonces : vidéos YouTube référencées par Wikidata ; aucun film complet n’est diffusé.
        </footer>
      </main>
      {drawer && <Drawer id={drawer} profile={profile} actions={actions} onClose={() => setDrawer(null)} onChange={() => setVersion(v => v + 1)} />}
      {playing && <Player t={playing} onClose={() => setPlaying(null)} />}
      {error && <div className="toast" role="alert">{error}</div>}
    </div>
  )
}

/* ---------- landing: split screen, profiles as a list ---------- */
function Landing({ profiles, onPick, onNew, onEdit, error, onError }: {
  profiles: Profile[] | null; onPick: (p: Profile) => void; onNew: () => void; onEdit: (p: Profile) => void; error: string; onError: (m: string) => void
}) {
  const [manage, setManage] = useState(false)
  const [facts, setFacts] = useState<{ titles: number; trailers: number; algos: number } | null>(null)
  useEffect(() => {
    if (!profiles) return
    Promise.all([api('/lab/dataset'), api('/lab/algorithms')])
      .then(([d, a]) => setFacts({ titles: d.films + d.series, trailers: d.with_trailer, algos: a.algorithms.length }))
      .catch(() => undefined)
  }, [profiles])
  return (
    <div className="landing">
      <section className="landing-intro">
        <Logo />
        <h1>Le cinéma qui <em>explique</em> ses choix.</h1>
        <p>Chaque sélection de CinéLab est calculée en direct par un algorithme de recommandation du cours, et chaque titre vous dit pourquoi il est là.
          Notez, regardez des bandes-annonces : les modèles s’adaptent sous vos yeux.</p>
        <div className="facts">
          <div><strong>{facts ? facts.titles.toLocaleString('fr') : '…'}</strong><span>films et séries</span></div>
          <div><strong>{facts ? facts.algos : '…'}</strong><span>algorithmes</span></div>
          <div><strong>{facts ? facts.trailers : '…'}</strong><span>bandes-annonces</span></div>
        </div>
      </section>
      <section className="landing-pick" aria-label="Profils">
        <span className="label">{manage ? 'Gestion' : 'Connexion'}</span>
        <h2>{manage ? 'Modifier un profil' : 'Choisissez votre profil'}</h2>
        <p className="hint">Les quatre premiers sont de vrais spectateurs MovieLens avec tout leur historique. Un nouveau profil démarre à froid.</p>
        {!profiles && <p className="note">Démarrage du serveur… (le premier lancement prépare le catalogue, cela peut prendre une minute)</p>}
        {profiles?.map(p => (
          <button key={p.id} className="who" onClick={() => {
            if (!manage) return onPick(p)
            if (p.movielens) return onError('Les profils MovieLens de démonstration ne sont pas modifiables.')
            onEdit(p)
          }}>
            <Avatar color={p.avatar} name={p.name} size={46} />
            <span className="meta"><b>{p.name}</b><small>{p.tagline}</small></span>
            <span className="go">{manage ? (p.movielens ? 'verrouillé' : 'modifier') : I.next}</span>
          </button>
        ))}
        {profiles && profiles.length < 12 && (
          <button className="who add" onClick={onNew}>
            <span className="avatar" style={{ width: 46, height: 46, fontSize: 22 }}>{I.plus}</span>
            <span className="meta"><b>Nouveau profil</b><small>Choisissez quelques genres, puis laissez les algorithmes apprendre</small></span>
          </button>
        )}
        <div className="row-actions">
          <button className="linkish" onClick={() => setManage(m => !m)}>{manage ? 'Terminer' : 'Gérer les profils'}</button>
          <a className="linkish" href="/admin">Administration</a>
        </div>
      </section>
      {error && <div className="toast" role="alert">{error}</div>}
    </div>
  )
}

/* ---------- sidebar ---------- */
function Sidebar({ page, go, profile, query, setQuery, leave }: {
  page: Page; go: (p: Page) => void; profile: Profile; query: string; setQuery: (q: string) => void; leave: () => void
}) {
  const [status, setStatus] = useState<Status | null>(null)
  useEffect(() => {
    let alive = true
    let timer: ReturnType<typeof setTimeout>
    const load = () => api<Status>('/lab/status').then(s => {
      if (!alive) return
      setStatus(s)
      if (s.ready < s.total) timer = setTimeout(load, 10000)
    }).catch(() => { if (alive) timer = setTimeout(load, 10000) })
    load()
    return () => { alive = false; clearTimeout(timer) }
  }, [])
  const items: [Page, string, string][] = [['home', 'Accueil', I.home], ['films', 'Films', I.films], ['series', 'Séries', I.series], ['list', 'Ma liste', I.list]]
  return (
    <nav className="side" aria-label="Navigation principale">
      <Logo onClick={() => go('home')} />
      <label className="side-search">
        <Icon s={I.search} />
        <input value={query} placeholder="Titre, personne, thème…" onChange={e => setQuery(e.target.value)} aria-label="Rechercher" />
      </label>
      <div className="menu">
        <span className="label">Regarder</span>
        {items.map(([p, label, icon]) => (
          <button key={p} className={page === p ? 'active' : ''} onClick={() => go(p)} aria-current={page === p ? 'page' : undefined}><Icon s={icon} />{label}</button>
        ))}
      </div>
      <div className="menu">
        <span className="label">Comprendre</span>
        <button className={page === 'lab' ? 'active' : ''} onClick={() => go('lab')} aria-current={page === 'lab' ? 'page' : undefined}><Icon s={I.lab} /><span>Lab<span className="long"> des algorithmes</span></span></button>
      </div>
      <div className="side-foot">
        {status && status.ready < status.total && (
          <div className="train" role="status">
            <b>Modèles : {status.ready}/{status.total}</b><br />{status.phase}
            <div className="bar"><i style={{ width: `${100 * status.ready / status.total}%` }} /></div>
          </div>
        )}
        <div className="me">
          <Avatar color={profile.avatar} name={profile.name} size={34} />
          <div><b>{profile.name}</b><button onClick={leave}>{I.swap} changer</button></div>
        </div>
      </div>
    </nav>
  )
}

/* ---------- home ---------- */
function useHome(profile: Profile, kind: string | null, version: number, onError: (m: string) => void) {
  const [home, setHome] = useState<Home | null>(null)
  const shown = useRef<Home | null>(null)
  useEffect(() => {
    let alive = true
    let timer: ReturnType<typeof setTimeout>
    const load = () => {
      // Only the first load of this page is a bandit impression; refreshes keep the slate already on screen
      const previous = shown.current?.rows.findIndex(r => r.id === 'bandit') ?? -1
      const query = `/home?profile=${profile.id}${kind ? `&kind=${kind}` : ''}${previous >= 0 ? '&bandit=false' : ''}`
      return api<Home>(query).then(h => {
        if (!alive) return
        if (previous >= 0) h.rows.splice(Math.min(previous, h.rows.length), 0, shown.current!.rows[previous])
        shown.current = h
        setHome(h)
        if (h.status.ready < h.status.total) timer = setTimeout(load, 15000)
      }).catch(e => alive && onError(e.message))
    }
    load()
    return () => { alive = false; clearTimeout(timer) }
  }, [profile.id, kind, version, onError])
  return home
}

function greeting() {
  const h = new Date().getHours()
  return h < 5 || h >= 18 ? 'Bonsoir' : 'Bonjour'
}

function Feed({ home, actions }: { home: Home; actions: Actions }) {
  return (
    <>
      {home.hero && <Spotlight hero={home.hero} actions={actions} />}
      {home.rows.map((r, i) => <Section key={r.id} row={r} index={i + 1} actions={actions} />)}
    </>
  )
}

function HomePage({ profile, kind, version, actions, onError }: { profile: Profile; kind: string | null; version: number; actions: Actions; onError: (m: string) => void }) {
  const home = useHome(profile, kind, version, onError)
  const algos = home ? new Set(home.rows.map(r => r.algo).filter(Boolean)).size : 0
  return (
    <>
      <header className="page-head">
        <div>
          <span className="label">{new Date().toLocaleDateString('fr-FR', { weekday: 'long', day: 'numeric', month: 'long' })}</span>
          <h1>{greeting()}, {profile.name}.</h1>
          <p>{home ? `${home.rows.length} sélections calculées pour vous par ${algos} algorithmes différents. Cliquez sur une étiquette verte pour voir comment.` : 'Calcul de vos sélections…'}</p>
        </div>
        {profile.genres_fr.length > 0 && <div className="taste" aria-label="Genres déclarés">{profile.genres_fr.map(g => <span key={g}>{g}</span>)}</div>}
      </header>
      {home ? <Feed home={home} actions={actions} /> : <p className="empty">Chargement des recommandations…</p>}
    </>
  )
}

function KindPage({ profile, kind, genres, version, actions, onError }: {
  profile: Profile; kind: 'film' | 'serie'; genres: Genre[]; version: number; actions: Actions; onError: (m: string) => void
}) {
  const [genre, setGenre] = useState('')
  const [items, setItems] = useState<Title[] | null>(null)
  const home = useHome(profile, kind, version, onError)
  useEffect(() => {
    if (!genre) return
    setItems(null)
    api<{ items: Title[] }>(`/browse?profile=${profile.id}&kind=${kind}&genre=${encodeURIComponent(genre)}`).then(r => setItems(r.items)).catch(e => onError(e.message))
  }, [genre, kind, profile.id, onError])
  const available = genres.filter(g => g.count > 0)
  return (
    <>
      <header className="page-head">
        <div>
          <span className="label">Catalogue</span>
          <h1>{kind === 'film' ? 'Films' : 'Séries'}</h1>
          <p>{genre ? 'Classés par moyenne bayésienne (ch.02), titres déjà vus compris.' : 'Sélections personnalisées. Filtrez par genre pour parcourir tout le catalogue.'}</p>
        </div>
      </header>
      <div className="chips" style={{ marginBottom: 30 }} role="group" aria-label="Genre">
        <button className={'chip' + (!genre ? ' on' : '')} onClick={() => setGenre('')}>Pour vous</button>
        {available.map(g => <button key={g.id} className={'chip' + (genre === g.id ? ' on' : '')} onClick={() => setGenre(g.id)}>{g.label}</button>)}
      </div>
      {genre
        ? (items ? (items.length ? <Grid items={items} actions={actions} /> : <p className="empty">Aucun titre dans ce genre.</p>) : <p className="empty">Chargement…</p>)
        : (home ? <Feed home={home} actions={actions} /> : <p className="empty">Chargement…</p>)}
    </>
  )
}

function ListPage({ profile, version, actions }: { profile: Profile; version: number; actions: Actions }) {
  const [items, setItems] = useState<Title[] | null>(null)
  const [hist, setHist] = useState<(Title & { rating: number | null })[]>([])
  useEffect(() => {
    api<{ items: Title[] }>(`/list?profile=${profile.id}`).then(r => setItems(r.items))
    api<{ items: (Title & { rating: number | null })[] }>(`/history?profile=${profile.id}`).then(r => setHist(r.items))
  }, [profile.id, version])
  return (
    <>
      <header className="page-head"><div><span className="label">Bibliothèque</span><h1>Ma liste</h1></div></header>
      {items && (items.length ? <Grid items={items} actions={actions} /> : <p className="empty">Votre liste est vide. Ajoutez des titres depuis leur fiche ({I.plus} Ma liste).</p>)}
      <section className="section" style={{ marginTop: 44 }}>
        <div className="section-head"><span className="num">{hist.length}</span><h2>Ce que les algorithmes savent de vous</h2></div>
        <p className="note">Vos avis (ou les notes MovieLens du spectateur) et vos signaux implicites : bandes-annonces lues, ajouts à la liste.</p>
        <Grid items={hist.map(h => ({ ...h, reason: h.rating ? `Avis : ${h.rating}/5` : 'Signal implicite' }))} actions={actions} />
      </section>
    </>
  )
}

function SearchPage({ query, actions }: { query: string; actions: Actions }) {
  const [res, setRes] = useState<{ items: Title[]; semantic: boolean } | null>(null)
  useEffect(() => {
    if (!query.trim()) return
    const t = setTimeout(() => api<{ items: Title[]; semantic: boolean }>(`/search?q=${encodeURIComponent(query.trim())}`).then(setRes).catch(() => undefined), 250)
    return () => clearTimeout(t)
  }, [query])
  return (
    <>
      <header className="page-head">
        <div>
          <span className="label">Recherche</span>
          <h1>« {query} »</h1>
          <p>TF-IDF sur titres, personnes et résumés, combiné à {res?.semantic === false ? 'une analyse sémantique latente' : 'des plongements de phrases multilingues'} (ch.03). Essayez un thème : « voyage dans le temps », « mafia », « robot ».</p>
        </div>
      </header>
      {res && (res.items.length ? <Grid items={res.items} actions={actions} /> : <p className="empty">Aucun résultat.</p>)}
    </>
  )
}

/* ---------- profile editor ---------- */
function ProfileEditor({ genres, profile, onDone, onError }: {
  genres: Genre[]; profile: Profile | null; onDone: (p?: Profile) => void; onError: (m: string) => void
}) {
  const [name, setName] = useState(profile?.name || '')
  const [avatar, setAvatar] = useState(profile?.avatar || AVATARS[Math.floor(Math.random() * AVATARS.length)])
  const [chosen, setChosen] = useState<string[]>(profile?.genres || [])
  const [busy, setBusy] = useState(false)
  async function save() {
    setBusy(true)
    try {
      const body = { name, avatar, genres: chosen }
      const p = profile ? await post<Profile>(`/profiles/${profile.id}`, body, 'PATCH') : await post<Profile>('/profiles', body)
      onDone(p)
    } catch (e) { onError((e as Error).message) } finally { setBusy(false) }
  }
  async function remove() {
    if (!profile || !confirm(`Supprimer le profil « ${profile.name} » et tout son historique ?`)) return
    await api(`/profiles/${profile.id}`, { method: 'DELETE' })
    onDone()
  }
  return (
    <div className="editor">
      <Logo />
      <span className="label" style={{ display: 'block', marginTop: 40 }}>{profile ? 'Modifier' : 'Nouveau profil'}</span>
      <h1 style={{ marginTop: 6 }}>{profile ? profile.name : 'Faisons connaissance'}</h1>
      <p>Un nouveau profil n’a aucun historique : c’est le <b>démarrage à froid</b>. Les genres choisis servent de profil déclaré aux algorithmes
        de contenu (TF-IDF) et aux hybrides, jusqu’à ce que vos avis prennent le relais.</p>
      <label className="field"><span>Nom</span><input type="text" value={name} maxLength={30} onChange={e => setName(e.target.value)} autoFocus /></label>
      <div className="field"><span>Avatar</span>
        <div className="avatar-pick">{AVATARS.map(a => (
          <button key={a} className={a === avatar ? 'on' : ''} onClick={() => setAvatar(a)} aria-label={`Style ${a}`} aria-pressed={a === avatar}>
            <Avatar color={a} name={name || '?'} size={48} />
          </button>
        ))}</div>
      </div>
      <div className="field"><span>Genres préférés · jusqu’à 8 · {chosen.length} choisi{chosen.length > 1 ? 's' : ''}</span>
        <div className="chips">
          {genres.map(g => (
            <button key={g.id} className={'chip' + (chosen.includes(g.id) ? ' on' : '')} aria-pressed={chosen.includes(g.id)}
              onClick={() => setChosen(c => c.includes(g.id) ? c.filter(x => x !== g.id) : c.length < 8 ? [...c, g.id] : c)}>
              {chosen.includes(g.id) ? `${I.check} ` : ''}{g.label}
            </button>
          ))}
        </div>
      </div>
      <div style={{ display: 'flex', gap: 12, marginTop: 30, flexWrap: 'wrap' }}>
        <button className="btn btn-brand" disabled={!name.trim() || busy} onClick={save}>{profile ? 'Enregistrer' : 'Créer le profil'} {I.next}</button>
        <button className="btn btn-ghost" onClick={() => onDone()}>Annuler</button>
        {profile && <button className="btn btn-ghost" style={{ marginLeft: 'auto' }} onClick={remove}>{I.close} Supprimer le profil</button>}
      </div>
    </div>
  )
}

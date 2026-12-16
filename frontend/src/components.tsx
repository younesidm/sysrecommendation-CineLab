import { useEffect, useRef, useState } from 'react'
import { api, Detail, length, post, Profile, Row, Title, years } from './api'
import { I, Icon } from './icons'

export type Actions = {
  open: (id: string, context?: { policy?: string }) => void
  play: (t: Title, context?: { policy?: string }) => void
  algo: (id: string) => void
}

export function Avatar({ color, name, size = 32 }: { color: string; name: string; size?: number }) {
  return <span className={`avatar av-${color}`} style={{ width: size, height: size, fontSize: size * 0.42 }} aria-hidden="true">{name.trim().charAt(0) || '?'}</span>
}

/* Poster with graceful fallbacks: letterbox for wide images (logos), striped placeholder when missing. */
export function Art({ t }: { t: Title }) {
  const [broken, setBroken] = useState(false)
  const [landscape, setLandscape] = useState(false)
  return (
    <>
      {t.poster && !broken
        ? <img src={t.poster} alt="" loading="lazy" referrerPolicy="no-referrer" onError={() => setBroken(true)}
            className={landscape ? 'letterbox' : undefined}
            onLoad={e => setLandscape(e.currentTarget.naturalWidth > e.currentTarget.naturalHeight)} />
        : <div className="placeholder"><span>{t.title}</span></div>}
      {t.kind === 'serie' && <span className="kind">SÉRIE</span>}
      {t.trailer && <span className="yt" title="Bande-annonce disponible">{I.play}</span>}
    </>
  )
}

function subline(t: Title) {
  return [years(t), t.genres_fr[0]].filter(Boolean).join(' · ')
}

export function Tile({ t, actions, policy, showReason = true }: { t: Title; actions: Actions; policy?: string; showReason?: boolean }) {
  const ctx = policy ? { policy } : undefined
  return (
    <article className="tile">
      <div className="art" role="button" tabIndex={0} aria-label={`Détails : ${t.title}`}
        onClick={() => actions.open(t.id, ctx)} onKeyDown={e => e.key === 'Enter' && actions.open(t.id, ctx)}>
        <Art t={t} />
        <div className="tools">
          {t.trailer && <button className="icon-btn primary" onClick={e => { e.stopPropagation(); actions.play(t, ctx) }} aria-label="Lire la bande-annonce" title="Bande-annonce"><Icon s={I.play} /></button>}
          <button className="icon-btn" onClick={e => { e.stopPropagation(); actions.open(t.id, ctx) }} aria-label="Détails" title="Détails"><Icon s={I.info} /></button>
        </div>
      </div>
      <button className="name" onClick={() => actions.open(t.id, ctx)} title={t.title}>{t.title}</button>
      <span className="sub">{subline(t)}</span>
      {showReason && t.reason && <span className="why">{t.reason}</span>}
    </article>
  )
}

export function Grid({ items, actions }: { items: Title[]; actions: Actions }) {
  return <div className="grid">{items.map(t => <Tile key={t.id} t={t} actions={actions} />)}</div>
}

function AlgoTag({ row, actions }: { row: Row; actions: Actions }) {
  if (!row.algo) return null
  return (
    <button className="algo-tag" onClick={() => actions.algo(row.algo!)} title="Ouvrir cet algorithme dans le Lab">
      {row.chapter ? `ch.${String(row.chapter).padStart(2, '0')} · ` : ''}{row.algo_name} {I.next}
    </button>
  )
}

/* A numbered section with its own scroll controls in the header. */
export function Section({ row, index, actions }: { row: Row; index: number; actions: Actions }) {
  const strip = useRef<HTMLDivElement>(null)
  const scroll = (dir: number) => strip.current?.scrollBy({ left: dir * strip.current.clientWidth * 0.8 })
  if (row.id === 'top10') return <Ranking row={row} index={index} actions={actions} />
  return (
    <section className="section">
      <div className="section-head">
        <span className="num">{String(index).padStart(2, '0')}</span>
        <h2>{row.title}</h2>
        <AlgoTag row={row} actions={actions} />
        <div className="nav">
          <button className="icon-btn" onClick={() => scroll(-1)} aria-label="Défiler vers la gauche">{I.prev}</button>
          <button className="icon-btn" onClick={() => scroll(1)} aria-label="Défiler vers la droite">{I.next}</button>
        </div>
      </div>
      <div className="strip" ref={strip}>
        {row.items.slice(0, 30).map(t => <Tile key={t.id} t={t} actions={actions} policy={row.policy} />)}
      </div>
    </section>
  )
}

/* Weekly chart as a two-column ranked table (not a carousel). */
function Ranking({ row, index, actions }: { row: Row; index: number; actions: Actions }) {
  return (
    <section className="section">
      <div className="section-head">
        <span className="num">{String(index).padStart(2, '0')}</span>
        <h2>{row.title}</h2>
        <AlgoTag row={row} actions={actions} />
      </div>
      <div className="ranking">
        {row.items.slice(0, 10).map((t, i) => (
          <button key={t.id} className="rank" onClick={() => actions.open(t.id)}>
            <span className="pos">{String(i + 1).padStart(2, '0')}</span>
            <span className="thumb"><Art t={t} /></span>
            <span><b>{t.title}</b><small>{t.reason || subline(t)}</small></span>
            <span className="play">{t.trailer ? I.play : ''}</span>
          </button>
        ))}
      </div>
    </section>
  )
}

/* ---------- YouTube IFrame API: detects trailers that cannot be played here (error 100/101/150) ---------- */
let ytApi: Promise<any> | null = null
export function loadYouTubeApi(): Promise<any> {
  const w = window as any
  if (!ytApi) {
    ytApi = new Promise(resolve => {
      if (w.YT?.Player) return resolve(w.YT)
      const previous = w.onYouTubeIframeAPIReady
      w.onYouTubeIframeAPIReady = () => { previous?.(); resolve(w.YT) }
      const script = document.createElement('script')
      script.src = 'https://www.youtube.com/iframe_api'
      document.head.appendChild(script)
    })
  }
  return ytApi
}

export function reportTrailer(item: string, code: number) {
  post('/trailer-report', { item, code }).catch(() => undefined)
}

export function YouTube({ id, muted = false, background = false, onPlaying, onFail }: {
  id: string; muted?: boolean; background?: boolean; onPlaying?: () => void; onFail?: (code: number) => void
}) {
  const host = useRef<HTMLDivElement>(null)
  const player = useRef<any>(null)
  const callbacks = useRef({ onPlaying, onFail })
  callbacks.current = { onPlaying, onFail }
  useEffect(() => {
    let alive = true
    loadYouTubeApi().then(YT => {
      if (!alive || !host.current) return
      const el = document.createElement('div')
      host.current.appendChild(el)
      player.current = new YT.Player(el, {
        videoId: id, host: 'https://www.youtube-nocookie.com', width: '100%', height: '100%',
        playerVars: { autoplay: 1, mute: muted ? 1 : 0, controls: background ? 0 : 1, loop: background ? 1 : 0, playlist: background ? id : undefined,
          rel: 0, modestbranding: 1, playsinline: 1, disablekb: background ? 1 : 0 },
        events: {
          onStateChange: (e: any) => { if (e.data === 1) callbacks.current.onPlaying?.() },
          onError: (e: any) => callbacks.current.onFail?.(e.data),
        },
      })
    })
    return () => { alive = false; player.current?.destroy?.(); player.current = null }
  }, [id, background]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const p = player.current
    if (p?.mute) { if (muted) p.mute(); else p.unMute() }
  }, [muted])
  return <div ref={host} className="yt-host" />
}

/* Wide image: YouTube HD thumbnail, then SD, then Wikipedia image, then poster.
   YouTube answers a missing HD thumbnail with a 120x90 grey placeholder, which counts as a failure. */
function Backdrop({ t }: { t: Title }) {
  return <BackdropImage key={t.id} t={t} />
}

function BackdropImage({ t }: { t: Title }) {
  const [step, setStep] = useState(0)
  const img = useRef<HTMLImageElement>(null)
  const sources = [t.trailer && `https://i.ytimg.com/vi/${t.trailer}/maxresdefault.jpg`, t.trailer && `https://i.ytimg.com/vi/${t.trailer}/hqdefault.jpg`, t.image, t.poster].filter(Boolean) as string[]
  const skip = (from: number) => setStep(s => (s === from ? from + 1 : s))
  useEffect(() => {
    const el = img.current // a cached image may have finished loading before React saw it
    if (el?.complete && el.naturalWidth > 0 && el.naturalWidth <= 120) skip(step)
  }, [step])
  if (step >= sources.length) return <div className="placeholder"><span>{t.title}</span></div>
  return <img ref={img} src={sources[step]} alt="" referrerPolicy="no-referrer"
    onLoad={e => { if (e.currentTarget.naturalWidth <= 120) skip(step) }} onError={() => skip(step)} />
}

/* Featured title: text panel + framed media panel, side by side. */
export function Spotlight({ hero, actions }: { hero: Detail & { row: string; algo_name?: string }; actions: Actions }) {
  const [start, setStart] = useState(false)
  const [playing, setPlaying] = useState(false)
  const [failed, setFailed] = useState(false)
  const [muted, setMuted] = useState(true)
  useEffect(() => {
    setStart(false); setPlaying(false); setFailed(false)
    const timer = setTimeout(() => setStart(true), 1800)
    return () => clearTimeout(timer)
  }, [hero.id])
  return (
    <section className="spotlight" aria-label="À la une">
      <div className="spot-text">
        <span className="label">À la une · {hero.kind === 'serie' ? 'série' : 'film'}</span>
        <h2>{hero.title}</h2>
        <div className="facts-line">
          {hero.match && <span className="match">{hero.match.percent} % pour vous</span>}
          {years(hero) && <span>{years(hero)}</span>}
          {length(hero) && <span>{length(hero)}</span>}
          {hero.genres_fr.length > 0 && <span>{hero.genres_fr.slice(0, 2).join(', ')}</span>}
        </div>
        <p>{hero.overview}</p>
        <div className="spot-actions">
          {hero.trailer && <button className="btn btn-brand" onClick={() => actions.play(hero)}><Icon s={I.play} />Bande-annonce</button>}
          <button className="btn btn-ghost" onClick={() => actions.open(hero.id)}><Icon s={I.info} />Fiche complète</button>
        </div>
        <span className="note">Choisi parce qu’il arrive en tête de « {hero.row} »{hero.algo_name ? ` (${hero.algo_name})` : ''}.</span>
      </div>
      <div className="spot-media">
        <Backdrop t={hero} />
        {start && hero.trailer && !failed && (
          <div className={'spot-video' + (playing ? ' visible' : '')}>
            <YouTube id={hero.trailer} muted={muted} background onPlaying={() => setPlaying(true)}
              onFail={code => { setFailed(true); reportTrailer(hero.id, code) }} />
          </div>
        )}
        {playing && !failed && <span className="algo-tag corner">{I.dot} aperçu muet</span>}
        {playing && !failed && (
          <button className="icon-btn sound" onClick={() => setMuted(m => !m)} aria-label={muted ? 'Activer le son' : 'Couper le son'} title={muted ? 'Activer le son' : 'Couper le son'}>
            {muted ? I.sound : I.close}
          </button>
        )}
      </div>
    </section>
  )
}

export function Player({ t, onClose }: { t: Title; onClose: () => void }) {
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    const key = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [onClose])
  return (
    <div className="player" role="dialog" aria-label={`Bande-annonce : ${t.title}`} onMouseDown={e => e.target === e.currentTarget && onClose()}>
      <div className="player-bar">
        <span><span className="label">Bande-annonce</span><br /><b>{t.title}</b></span>
        <button className="icon-btn" onClick={onClose} aria-label="Fermer">{I.close}</button>
      </div>
      <div className="player-frame">
        {t.trailer && !failed && <YouTube id={t.trailer} onFail={code => { setFailed(true); reportTrailer(t.id, code) }} />}
        {t.trailer && failed && (
          <div className="no-trailer"><div>
            <h2>{t.title}</h2>
            <p>Le propriétaire de cette bande-annonce ne permet pas de la lire sur un autre site depuis votre région.</p>
            <a className="btn btn-brand" href={`https://www.youtube.com/watch?v=${t.trailer}`} target="_blank" rel="noreferrer" style={{ marginTop: 12 }}>Regarder sur YouTube {I.next}</a>
          </div></div>
        )}
        {!t.trailer && <div className="no-trailer"><div><h2>{t.title}</h2><p>Aucune bande-annonce officielle n’est référencée sur Wikidata pour ce titre.</p></div></div>}
      </div>
    </div>
  )
}

const RATINGS: { value: 'down' | 'up' | 'love'; rating: number; label: string; icon: string }[] = [
  { value: 'down', rating: 1, label: 'Pas pour moi', icon: I.down },
  { value: 'up', rating: 4, label: 'J’aime', icon: I.up },
  { value: 'love', rating: 5, label: 'J’adore', icon: I.love },
]

/* Title details in a side drawer. */
export function Drawer({ id, profile, actions, onClose, onChange }: {
  id: string; profile: Profile; actions: Actions; onClose: () => void; onChange: () => void
}) {
  const [d, setD] = useState<Detail | null>(null)
  const [error, setError] = useState('')
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    setD(null)
    api<Detail>(`/titles/${id}?profile=${profile.id}`).then(setD).catch(e => setError(e.message))
    box.current?.scrollTo(0, 0)
  }, [id, profile.id])
  useEffect(() => {
    // Escape closes the trailer player first when it is open above the drawer
    const key = (e: KeyboardEvent) => e.key === 'Escape' && !document.querySelector('.player') && onClose()
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [onClose])
  async function rate(value: 'down' | 'up' | 'love') {
    if (!d) return
    const current = RATINGS.find(x => x.rating === d.my_rating)?.value
    const r = await post<{ rating: number | null }>('/rate', { profile: profile.id, item: d.id, value: current === value ? null : value })
    setD(prev => prev && { ...prev, my_rating: r.rating })
    onChange()
  }
  async function toggle() {
    if (!d) return
    const r = await post<{ in_list: boolean }>('/list/toggle', { profile: profile.id, item: d.id })
    setD(prev => prev && { ...prev, in_list: r.in_list })
    onChange()
  }
  return (
    <div className="scrim" onMouseDown={e => e.target === e.currentTarget && onClose()}>
      <aside className="drawer" ref={box} role="dialog" aria-modal="true" aria-label={d?.title || 'Fiche'}>
        <div className="drawer-top">
          <span className="label">Fiche {d?.kind === 'serie' ? 'série' : 'film'}</span>
          <button className="icon-btn" onClick={onClose} aria-label="Fermer">{I.close}</button>
        </div>
        {error && <div className="drawer-body"><p className="warn">{error}</p></div>}
        {!d && !error && <div className="drawer-media" />}
        {d && (
          <>
            <div className="drawer-media"><Backdrop t={d} /></div>
            <div className="drawer-body">
              <h2>{d.title}</h2>
              <div className="facts-line">
                {d.match && <span className="match" title={`Note prédite par la factorisation matricielle (SGD) : ${d.match.predicted}/5`}>{d.match.percent} % pour vous</span>}
                {years(d) && <span>{years(d)}</span>}
                {length(d) && <span>{length(d)}</span>}
                {d.mean && <span title={`${d.ratings} notes MovieLens`}>{I.star} {d.mean.toFixed(1)} · {d.ratings} notes</span>}
              </div>
              <div className="actions">
                <button className="btn btn-brand" onClick={() => actions.play(d)} disabled={!d.trailer}><Icon s={I.play} />{d.trailer ? 'Bande-annonce' : 'Pas de bande-annonce'}</button>
                <button className={'btn btn-ghost' + (d.in_list ? ' on' : '')} onClick={toggle}>{d.in_list ? <><Icon s={I.check} />Dans ma liste</> : <><Icon s={I.plus} />Ma liste</>}</button>
              </div>
              <div className="rate" role="group" aria-label="Votre avis">
                {RATINGS.map(r => (
                  <button key={r.value} className={d.my_rating === r.rating ? 'on' : ''} aria-pressed={d.my_rating === r.rating} onClick={() => rate(r.value)} title={`Note ${r.rating}/5`}>
                    <Icon s={r.icon} />{r.label}
                  </button>
                ))}
              </div>
              <p className="overview">{d.overview || 'Aucun résumé disponible.'}</p>
              <span className="source">
                Résumé : Wikipédia {d.overview_lang === 'fr' ? 'français' : 'anglais'}
                {(d.wiki_fr || d.wiki_en) && <> · <a href={d.wiki_fr || d.wiki_en!} target="_blank" rel="noreferrer">lire l’article</a></>}
                {d.trailer && <> · bande-annonce : YouTube via Wikidata</>}
              </span>
              <dl className="facts-table">
                {d.directors.length > 0 && <><dt>{d.kind === 'serie' ? 'Création' : 'Réalisation'}</dt><dd>{d.directors.slice(0, 3).join(', ')}</dd></>}
                {d.cast.length > 0 && <><dt>Distribution</dt><dd>{d.cast.slice(0, 6).join(', ')}</dd></>}
                <dt>Genres</dt><dd>{d.genres_fr.join(', ')}</dd>
                {d.countries.length > 0 && <><dt>Pays</dt><dd>{d.countries.slice(0, 3).join(', ')}</dd></>}
              </dl>
              {d.also_watched && d.also_watched.length > 0 && <MiniList title="Vus par les mêmes spectateurs" note="ch.04 · co-occurrences" items={d.also_watched} actions={actions} />}
              {d.similar && d.similar.length > 0 && <MiniList title="Au contenu proche" note="ch.03 · TF-IDF" items={d.similar} actions={actions} />}
            </div>
          </>
        )}
      </aside>
    </div>
  )
}

function MiniList({ title, note, items, actions }: { title: string; note: string; items: Title[]; actions: Actions }) {
  return (
    <>
      <h3>{title} <span className="algo-tag">{note}</span></h3>
      <div className="mini-list">
        {items.slice(0, 8).map(t => (
          <button key={t.id} className="mini" onClick={() => actions.open(t.id)}>
            <span className="thumb"><Art t={t} /></span>
            <span className="t"><b>{t.title}</b><small>{subline(t)}</small></span>
          </button>
        ))}
      </div>
    </>
  )
}

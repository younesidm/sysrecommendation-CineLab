export type Title = {
  id: string; kind: 'film' | 'serie'; title: string; title_en: string; year: number | null; end_year: number | null
  genres: string[]; genres_fr: string[]; poster: string | null; image: string | null; trailer: string | null
  duration: number | null; seasons: number | null; score?: number | null; reason?: string | null
}
export type Detail = Title & {
  directors: string[]; cast: string[]; countries: string[]; keywords: string[]; overview: string; overview_lang: string
  wiki_fr: string | null; wiki_en: string | null; trailer_lang: string | null; ratings: number; mean: number | null
  match?: { percent: number; predicted: number }; my_rating?: number | null; in_list?: boolean
  similar?: Title[]; also_watched?: Title[]
}
export type Row = { id: string; title: string; algo: string | null; algo_name?: string; chapter?: number; items: Title[]; policy?: string; ms?: number }
export type Profile = { id: number; name: string; avatar: string; key: string; genres: string[]; genres_fr: string[]; tagline: string; movielens: boolean; history: number }
export type Home = { hero: (Detail & { row: string; algo_name?: string }) | null; rows: Row[]; status: { phase: string; ready: number; total: number } }

/* Administration session: a token kept for this browser tab only, sent only from the /admin section. */
const TOKEN_KEY = 'cinelab-admin-token'
export const inAdmin = () => window.location.pathname.startsWith('/admin')
export const adminToken = {
  get: () => sessionStorage.getItem(TOKEN_KEY),
  set: (t: string) => sessionStorage.setItem(TOKEN_KEY, t),
  clear: () => sessionStorage.removeItem(TOKEN_KEY),
}

export async function api<T = any>(path: string, options: RequestInit = {}): Promise<T> {
  const token = inAdmin() ? adminToken.get() : null
  const auth: Record<string, string> = token ? { Authorization: `Bearer ${token}` } : {}
  const response = await fetch('/api' + path, { ...options, headers: { 'Content-Type': 'application/json', ...auth, ...options.headers } })
  if (response.status === 401 && token) {
    adminToken.clear()
    window.dispatchEvent(new Event('cinelab-admin-logout'))
  }
  if (!response.ok) {
    const data = await response.json().catch(() => ({}))
    const detail = typeof data.detail === 'string' ? data.detail : Array.isArray(data.detail) ? data.detail.map((d: any) => d.msg).join(' ; ') : ''
    throw new Error(detail || `Erreur ${response.status}`)
  }
  return response.status === 204 ? (undefined as T) : response.json()
}

export const post = <T = any>(path: string, body: unknown, method = 'POST') => api<T>(path, { method, body: JSON.stringify(body) })

export function backdrop(t: { trailer: string | null; image: string | null; poster: string | null }, size: 'max' | 'hq' = 'max') {
  if (t.trailer) return `https://i.ytimg.com/vi/${t.trailer}/${size === 'max' ? 'maxresdefault' : 'hqdefault'}.jpg`
  return t.image || t.poster
}

export function years(t: Title) {
  if (t.kind === 'serie') return t.year ? `${t.year}${t.end_year ? '–' + t.end_year : '–'}` : ''
  return t.year ? String(t.year) : ''
}

export function length(t: Title) {
  if (t.kind === 'serie') return t.seasons ? `${t.seasons} saison${t.seasons > 1 ? 's' : ''}` : 'Série'
  if (!t.duration) return ''
  return `${Math.floor(t.duration / 60)} h ${String(t.duration % 60).padStart(2, '0')} min`
}

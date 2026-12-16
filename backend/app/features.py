"""Item representations (chapter 3): TF-IDF text, genre and attribute blocks, semantic embeddings."""
import hashlib
import threading
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, normalize

from .core import GENRES_FR, normalize_rows

EMBEDDING_MODEL = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
FRENCH_STOP = '''au aux avec ce ces dans de des du elle en et eux il ils je la le les leur lui ma mais me même mes moi mon
ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un une vos votre vous c d j l à m n s t y
été étée étées étés étant suis es est sommes êtes sont serai sera seront ai as avons avez ont eu avait avaient fut film
films série séries sorti sortie réalisé américain américaine britannique français française'''.split()


def item_text(it):
    genres = ' '.join(it['genres'] + [GENRES_FR.get(g, '') for g in it['genres']])
    people = ' '.join(n.replace(' ', '_') for n in it['directors'] + it['cast'])
    return ' '.join([it['title'], it['title'], it['title_en'], genres, ' '.join(it['keywords']), people,
                     it['overview_en'], it['overview_fr']])


def embedding_text(it):
    overview = it['overview_en'] or it['overview_fr']
    return f"{it['title_en']}. {', '.join(it['genres'])}. {' '.join(it['keywords'][:8])}. {overview}"[:1500]


class Features:
    def __init__(self, catalog, state_dir):
        self.catalog = catalog
        items = catalog.items
        self.vectorizer = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=30000,
                                          strip_accents='unicode', stop_words=list(ENGLISH_STOP_WORDS) + FRENCH_STOP)
        self.X = self.vectorizer.fit_transform([item_text(it) for it in items]).tocsr().astype(np.float32)
        self.terms = np.array(self.vectorizer.get_feature_names_out())
        self.Gn = normalize_rows(catalog.G)
        attrs = [[f'dir:{d}' for d in it['directors']] + [f'cast:{c}' for c in it['cast'][:5]]
                 + [f'decade:{(it["year"] or 0) // 10 * 10}', f'kind:{it["kind"]}'] + [f'country:{c}' for c in it['countries']]
                 for it in items]
        self.attr_names = MultiLabelBinarizer(sparse_output=True)
        self.Att = normalize(self.attr_names.fit_transform(attrs).astype(np.float32).tocsr())
        self.state_dir = Path(state_dir)
        self._model, self._lock = None, threading.Lock()
        self.embedding_kind = 'pending'
        self.E = self._lsa()  # replaced by sentence embeddings once ready

    # ---- embeddings ----
    def _lsa(self):
        from sklearn.decomposition import TruncatedSVD
        Z = TruncatedSVD(n_components=128, random_state=0).fit_transform(self.X)
        return normalize_rows(Z).astype(np.float32)

    def load_embeddings(self, status):
        texts = [embedding_text(it) for it in self.catalog.items]
        digest = hashlib.sha1(('\n'.join(texts) + EMBEDDING_MODEL).encode()).hexdigest()[:12]
        cache = self.state_dir / f'embeddings-{digest}.npy'
        try:
            status('Chargement du modèle Sentence Transformers…')
            model = self.model()
            if cache.exists():
                self.E = np.load(cache)
            else:
                status('Encodage sémantique du catalogue…')
                self.E = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
                try:
                    np.save(cache, self.E)
                except OSError as error:  # cache only: the embeddings are still used
                    status(f'Cache des plongements non écrit ({error.strerror})')
            self.embedding_kind = 'sentence-transformers'
        except Exception as error:  # offline or missing model: keep the LSA fallback, say so
            self.embedding_kind = f'lsa (repli : {type(error).__name__})'

    def model(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(EMBEDDING_MODEL, device='cpu')
            return self._model

    def encode_query(self, text):
        if self.embedding_kind != 'sentence-transformers':
            return None
        return self.model().encode([text], normalize_embeddings=True)[0].astype(np.float32)

    # ---- block combination (chapter 3, §10) ----
    def blocks(self, lt, lg, la):
        """x_i = [√λt t_i ; √λg g_i ; √λa a_i] so that x_i·x_j = Σ λ·(block dot products)."""
        return sparse.hstack([self.X * np.sqrt(lt), sparse.csr_matrix(self.Gn) * np.sqrt(lg), self.Att * np.sqrt(la)]).tocsr()

    def top_terms(self, profile_vec, item, n=4):
        """Terms contributing most to cosine(profile, item) in TF-IDF space."""
        row = self.X[item]
        contrib = row.multiply(profile_vec).toarray().ravel() if sparse.issparse(profile_vec) else row.toarray().ravel() * np.asarray(profile_vec).ravel()
        idx = np.argsort(-contrib)[:n]
        return [self.terms[j].replace('_', ' ') for j in idx if contrib[j] > 0]

"""Single source of truth: chapter, family, formula, steps, parameters and execution of every algorithm."""
from dataclasses import dataclass, field
from typing import Callable

from ..core import Out
from . import baselines, content, hybrid, neighbors, ranking
from .factorization import explain_latent

CHAPTERS = {
    2: 'Baselines, exploration et recommandation adaptative',
    3: 'Recommandation fondée sur le contenu',
    4: 'Filtrage collaboratif par voisinage',
    5: 'Factorisation matricielle',
    6: 'Learning to Rank et feedback implicite',
    7: 'Systèmes de recommandation hybrides',
    8: 'Recommandation neuronale : NCF et Two-Tower',
    9: 'Recommandation séquentielle et Transformers',
    10: 'Recommandation par graphes : LightGCN',
}


def P(default, lo, hi, label, help_='', step=None):
    return {'default': default, 'min': lo, 'max': hi, 'label': label, 'help': help_,
            'step': step or (1 if isinstance(default, int) else 0.05)}


def C(default, choices, label, help_=''):
    return {'default': default, 'choices': choices, 'label': label, 'help': help_}


@dataclass
class Algo:
    id: str
    name: str
    chapter: int
    family: str
    summary: str
    formula: str
    steps: list
    run: Callable
    params: dict = field(default_factory=dict)
    model: str | None = None
    kind: str = 'ranking'
    predict: Callable | None = None
    explain: Callable | None = None
    simplified: bool = False
    personalized: bool = True

    def defaults(self, overrides=None):
        values = {k: spec['default'] for k, spec in self.params.items()}
        for k, v in (overrides or {}).items():
            spec = self.params.get(k)
            if spec is None:
                continue
            if 'choices' in spec:
                if v not in spec['choices']:
                    raise ValueError(f'{spec["label"]} : valeur non autorisée')
                values[k] = v
            else:
                v = type(spec['default'])(v)
                if not spec['min'] <= v <= spec['max']:
                    raise ValueError(f'{spec["label"]} doit être entre {spec["min"]} et {spec["max"]}')
                values[k] = v
        return values

    def describe(self):
        return {k: v for k, v in self.__dict__.items() if k not in ('run', 'predict', 'explain')} | {
            'chapter_title': CHAPTERS[self.chapter], 'rating_prediction': self.predict is not None}


def model_run(model_id):
    def run(ctx, env, p):
        return env.models.get(model_id).scores(ctx, env, p)
    return run


def model_predict(model_id):
    def predict(ctx, env, p, items):
        return env.models.get(model_id).predict(ctx, items)
    return predict


def model_explain(model_id):
    def explain(ctx, env, item, out, p):
        return explain_latent(env.models.get(model_id), ctx, env, item)
    return explain


def content_explain(ctx, env, item, out, p):
    return content.explain(ctx, env, item, out)


def knn_explain(ctx, env, item, out, p):
    return neighbors.explain_item_knn(ctx, env, item, {'shrink': p.get('shrink', 10)})


def user_knn_explain(ctx, env, item, out, p):
    contrib = out.info.get('contrib')
    if contrib is None or contrib[item] == 0:
        return None
    return f'{int(contrib[item])} spectateurs aux goûts proches l’ont noté'


def hybrid_explain(ctx, env, item, out, p):
    return hybrid.explain(out, item)


def pop_explain(ctx, env, item, out, p):
    ds = env.ds
    n, mean = int(ds.item_count[item]), ds.item_mean[item]
    return f'{n} spectateurs · moyenne {mean:.1f}/5' if n else 'Nouveauté'


MMR = {'lambda': P(0.7, 0.0, 1.0, 'λ MMR', '1 = pertinence seule ; plus bas = plus de diversité'),
       'pool': P(50, 10, 200, 'Candidats MMR', 'MMR choisit parmi ces meilleurs candidats', 10),
       'k_mmr': P(20, 5, 40, 'Taille de la liste diversifiée')}
KNN = {'k': P(30, 1, 200, 'k voisins'), 'shrink': P(10, 0, 100, 'λ atténuation', 's̃ = n/(n+λ)·s'),
       'min_contrib': P(2, 1, 10, 'Contributeurs minimum', 'Sinon l’item n’est pas classé (repli)')}
CF = C('ials', ['ials', 'item_knn', 'mf'], 'Composant collaboratif')

ALGOS = [
    # ---------------- Chapter 2 ----------------
    Algo('popularity', 'Popularité (comptage)', 2, 'Références', 'Nombre de spectateurs distincts ayant interagi.',
         'score(i) = |{u : u a interagi avec i}|', ['Compter les spectateurs distincts par titre.', 'Trier par ce nombre.'],
         baselines.popularity, explain=pop_explain, personalized=False),
    Algo('mean_rating', 'Moyenne brute des notes', 2, 'Références', 'Moyenne des notes — fragile sur de petits effectifs.',
         'score(i) = r̄_i', ['Calculer la moyenne des notes.', 'Écarter les titres sous le seuil de notes.'],
         baselines.mean_rating, {'n_min': P(1, 1, 50, 'Notes minimum')}, explain=pop_explain, personalized=False),
    Algo('bayes_mean', 'Moyenne bayésienne (régularisée)', 2, 'Références', 'Rétrécit la moyenne vers μ0 selon le volume de notes.',
         's(i) = (n_i r̄_i + m μ0) / (n_i + m)', ['μ0 = moyenne globale d’entraînement.', 'm règle la force du retour vers μ0.'],
         baselines.bayes_mean, {'m': P(20, 0, 500, 'Force m', 'm = 0 : moyenne brute')}, explain=pop_explain, personalized=False),
    Algo('liked_rate', 'Taux d’appréciation lissé (Beta–Bernoulli)', 2, 'Références', 'Proportion de notes ≥ 4, lissée par un a priori Beta.',
         'p̃ = (c + m p0) / (n + m)', ['Succès c = notes ≥ 4 ; essais n = notes.', 'p0 = taux global ; m = concentration de l’a priori.'],
         baselines.liked_rate, {'m': P(50, 0, 1000, 'Concentration m', step=10)}, explain=pop_explain, personalized=False),
    Algo('window', 'Popularité récente (fenêtre glissante)', 2, 'Tendances', 'Événements des W derniers jours.',
         'popW(i,t) = Σ 1[t − W ≤ t_e < t]', ['Horloge : l’historique MovieLens est recalé pour finir au lancement de l’application.', 'Compter les événements récents.'],
         baselines.window, {'days': P(180, 1, 3650, 'Fenêtre W (jours)', step=10)}, explain=pop_explain, personalized=False),
    Algo('decay', 'Tendance à décroissance exponentielle', 2, 'Tendances', 'Chaque événement pèse 2^(−âge/h).',
         'poph(i,t) = Σ 2^(−(t − t_e)/h)', ['Un événement vieux de h jours pèse 0,5.', 'Aucun effet de bord brutal.'],
         baselines.decay, {'half_life': P(90, 1, 3650, 'Demi-vie h (jours)', step=5)}, explain=pop_explain, personalized=False),
    Algo('acceleration', 'Accélération de tendance', 2, 'Tendances', 'Rapport entre la fenêtre récente et la précédente.',
         'acc(i) = (c_[t−W,t) + 1) / (c_[t−2W,t−W) + 1)', ['Compter deux fenêtres consécutives.', 'Exiger un volume récent minimal.'],
         baselines.acceleration, {'days': P(180, 7, 1825, 'Fenêtre W (jours)', step=7), 'min_recent': P(3, 1, 50, 'Volume récent minimum')},
         explain=pop_explain, personalized=False),
    Algo('epsilon_greedy', 'ε-greedy', 2, 'Bandits', 'Meilleure moyenne observée, sauf avec probabilité ε : choix uniforme.',
         'A_t = uniforme avec prob. ε ; argmax_a Q_a sinon ; Q ← Q + (R − Q)/N', ['Les bras sont des séries « à découvrir ».', 'Récompense = clic ou bande-annonce dans la rangée.'],
         None, {'epsilon': P(0.1, 0.0, 1.0, 'ε')}, kind='bandit', personalized=False),
    Algo('ucb1', 'UCB1', 2, 'Bandits', 'Moyenne + bonus d’incertitude : un bras peu testé est essayé.',
         'UCB_a(t) = Q_a(t) + √(2 ln t / N_a(t))', ['Chaque bras d’abord essayé une fois.', 'Le bonus diminue quand N_a augmente.'],
         None, kind='bandit', personalized=False),
    Algo('thompson', 'Thompson Sampling (Beta–Bernoulli)', 2, 'Bandits', 'Tire une qualité plausible pour chaque bras puis choisit le maximum.',
         'θ̃_a ∼ Beta(α_a, β_a) ; A_t = argmax θ̃_a ; α += R, β += 1 − R', ['A priori Beta(1,1).', 'Seuls les bras montrés sont mis à jour.'],
         None, kind='bandit', personalized=False),
    # ---------------- Chapter 3 ----------------
    Algo('tfidf', 'TF-IDF + profil pondéré', 3, 'Basés sur le contenu', 'Profil = moyenne pondérée des titres appréciés, comparée par cosinus.',
         'p_u = Σ w_ui x_i / Σ w_ui (normalisé) ; score = cos(p_u, x_i)',
         ['Texte : titre ×2, genres, mots-clés MovieLens/Wikidata, réalisateurs, acteurs, résumés.', 'TF-IDF unigrammes + bigrammes, TF sous-linéaire, L2.',
          'Poids w = note − 3 pour les titres aimés, 1 pour une bande-annonce ou « Ma liste ».', 'Repli explicite : intérêts déclarés, puis popularité.'],
         content.tfidf_profile, explain=content_explain),
    Algo('tfidf_recency', 'TF-IDF + récence du profil', 3, 'Basés sur le contenu', 'Les goûts récents pèsent davantage.',
         'w_ui(t) = a_ui × 2^(−(t − t_ui)/h)', ['Même représentation TF-IDF.', 'Chaque contribution vieillit avec une demi-vie h.'],
         content.tfidf_recency, {'half_life': P(180, 1, 3650, 'Demi-vie h (jours)', step=10)}, explain=content_explain),
    Algo('rocchio', 'Rocchio (préférences négatives)', 3, 'Basés sur le contenu', 'Ajoute les intérêts déclarés et retire les titres rejetés.',
         'p̃ = α q + β moy(x_i, i∈H⁺) − γ moy(x_j, j∈H⁻)', ['q = genres choisis à la création du profil.', 'H⁺ = notes ≥ 3,5 ; H⁻ = notes ≤ 2 ou « Pas pour moi ».'],
         content.rocchio, {'alpha': P(1.0, 0.0, 3.0, 'α (requête)'), 'beta': P(0.75, 0.0, 3.0, 'β (aimés)'), 'gamma': P(0.25, 0.0, 3.0, 'γ (rejetés)')},
         explain=content_explain),
    Algo('content_blocks', 'Texte + genres + attributs (blocs pondérés)', 3, 'Basés sur le contenu', 'Composition explicite des blocs pour contrôler leur influence.',
         'x_i = [√λt t_i ; √λg g_i ; √λa a_i] ⇒ x_i·x_j = Σ λ (produits par bloc)', ['Blocs normalisés à norme 1.', 'Attributs : réalisateurs, acteurs, décennie, pays, film/série.', 'Poids ramenés à une somme de 1.'],
         content.blocks, {'lambda_text': P(0.5, 0.0, 1.0, 'λ texte'), 'lambda_genres': P(0.3, 0.0, 1.0, 'λ genres'), 'lambda_attributes': P(0.2, 0.0, 1.0, 'λ attributs')}),
    Algo('embeddings', 'Embeddings sémantiques (Sentence Transformers)', 3, 'Basés sur le contenu', 'Proximité de sens, même sans mot commun.',
         'score = max(0, cos(Σ w e_i / Σ w, e_i))', ['Modèle multilingue paraphrase-multilingual-MiniLM-L12-v2 exécuté sur CPU.', 'Résumés Wikipedia encodés une fois, puis mis en cache.'],
         content.embeddings, explain=content_explain),
    Algo('content_mmr', 'Contenu + MMR (diversification)', 3, 'Basés sur le contenu', 'Réordonne pour éviter cinq titres quasi identiques.',
         'MMR(i|S) = λ rel(u,i) − (1 − λ) max_{j∈S} sim(i,j)', ['Pertinence : TF-IDF ou embeddings.', 'Similarité entre titres : cosinus des embeddings.', 'λ = 1 retrouve l’ordre de pertinence.'],
         content.diversified, {**MMR, 'base': C('embeddings', ['embeddings', 'tfidf'], 'Pertinence de base')}),
    # ---------------- Chapter 4 ----------------
    Algo('user_knn', 'User-KNN (Pearson)', 4, 'Collaboratif — voisinage', 'Prédit la note à partir des spectateurs aux goûts proches.',
         'r̂_ui = μ_u + Σ_{v∈N_k(u,i)} s̃(u,v)(r_vi − μ_v) / Σ s̃(u,v)',
         ['Pearson sur les titres notés en commun.', 'Support minimum n_min puis atténuation n/(n+λ).', 'k meilleurs voisins ayant noté le titre, poids positifs.', 'Repli : moyenne utilisateur → moyenne item → moyenne globale.'],
         neighbors.user_knn, {**KNN, 'n_min': P(3, 1, 50, 'Support minimum n_min')}, predict=neighbors.user_knn_ratings, explain=user_knn_explain),
    Algo('item_knn', 'Item-KNN (cosinus ajusté)', 4, 'Collaboratif — voisinage', '« Parce que vous avez aimé… » : titres notés de façon similaire.',
         's(i,j) = Σ e_ui e_uj / √(Σ e_ui² Σ e_uj²), e_ui = r_ui − μ_u ; r̂_ui = μ_u + Σ s̃(i,j)(r_uj − μ_u)/Σ s̃',
         ['Résidus centrés par utilisateur.', 'Atténuation |U_ij|/(|U_ij|+λ).', 'k titres les plus proches parmi ceux notés par l’utilisateur.'],
         neighbors.item_knn, dict(KNN), predict=neighbors.item_knn_ratings, explain=knn_explain),
    Algo('cooc_cosine', 'Co-occurrences — cosinus binaire', 4, 'Collaboratif — voisinage', 'Feedback implicite : regardés ensemble.',
         'cos(i,j) = c_ij / √(|U_i||U_j|) ; score(u,i) = Σ_{j∈I_u} s(i,j)', ['B_ui = 1 si au moins un événement.', 'Support minimum des co-occurrences.'],
         neighbors.cooc('cosine'), {'min_support': P(2, 1, 20, 'Support minimum c_ij')}),
    Algo('cooc_jaccard', 'Co-occurrences — Jaccard', 4, 'Collaboratif — voisinage', 'Intersection rapportée à l’union des publics.',
         'J(i,j) = c_ij / (|U_i| + |U_j| − c_ij)', ['Même matrice B binaire.', 'Normalisation par l’union.'],
         neighbors.cooc('jaccard'), {'min_support': P(2, 1, 20, 'Support minimum c_ij')}),
    Algo('cooc_lift', 'Co-occurrences — lift', 4, 'Collaboratif — voisinage', 'Rapport à l’indépendance : fort sur les petits effectifs.',
         'lift(i,j) = (c_ij/m) / ((|U_i|/m)(|U_j|/m))', ['m = nombre de spectateurs.', 'Ni une probabilité, ni une causalité.'],
         neighbors.cooc('lift'), {'min_support': P(3, 1, 20, 'Support minimum c_ij')}),
    # ---------------- Chapter 5 ----------------
    Algo('bias', 'Biais seuls (μ + b_u + b_i)', 5, 'Factorisation matricielle', 'La baseline indispensable : sans facteurs latents.',
         'r̂_ui = μ + b_u + b_i', ['Biais appris par SGD et régularisés.', 'Équivaut à --factors 0 dans le TP.'],
         model_run('bias'), model='bias', predict=model_predict('bias')),
    Algo('mf_sgd', 'Factorisation biaisée — SGD', 5, 'Factorisation matricielle', 'Facteurs latents appris note par note.',
         'L = ½ Σ [e_ui² + λf(‖p_u‖² + ‖q_i‖²) + λb(b_u² + b_i²)] ; p_u ← p_u + η(e q_i − λf p_u)',
         ['k = 32 facteurs, η = 0,01, λf = 0,05, λb = 0,02.', 'Copie de p_old et q_old avant chaque mise à jour.', 'Meilleur état conservé selon une validation de 5 %.', 'Nouveau profil : fold-in par moindres carrés, Q fixé.'],
         model_run('mf_sgd'), model='mf_sgd', predict=model_predict('mf_sgd'), explain=model_explain('mf_sgd')),
    Algo('mf_als', 'Factorisation biaisée — ALS', 5, 'Factorisation matricielle', 'Résout alternativement un bloc utilisateurs puis un bloc items.',
         '(X_uᵀX_u + D_u) z_u = X_uᵀ y_u, z_u = [b_u ; p_u], D_u = n_u diag(λb, λf…)', ['Moindres carrés augmentés (numpy.linalg.lstsq).', 'Même objectif que la version SGD.'],
         model_run('mf_als'), model='mf_als', predict=model_predict('mf_als'), explain=model_explain('mf_als')),
    Algo('svd', 'SVD classique (avec imputation)', 5, 'Factorisation matricielle', 'Exige une matrice complète : les absences sont imputées.',
         'Z ≈ U_k Σ_k V_kᵀ, Z_ui = r_ui − μ_u si observé, 0 sinon', ['Centrage par utilisateur.', 'Rang 20 (scipy.sparse.linalg.svds).', 'Montre pourquoi apprendre sur les seules observations.'],
         model_run('svd'), model='svd', predict=model_predict('svd')),
    Algo('ials', 'ALS implicite (préférence + confiance)', 5, 'Factorisation matricielle', 'Toutes les absences comptent, avec une faible confiance.',
         'z_ui = 1[a_ui > 0], c_ui = 1 + α a_ui ; (QᵀQ + Qᵀ(C_u − I)Q + λI) p_u = QᵀC_u z_u', ['QᵀQ partagé entre utilisateurs.', 'α = 10, λ = 0,1, k = 32.'],
         model_run('ials'), model='ials', explain=model_explain('ials')),
    # ---------------- Chapter 6 ----------------
    Algo('bpr', 'BPR-MF', 6, 'Learning to Rank', 'Apprend que l’item positif passe devant un item non observé.',
         'max Σ log σ(s_ui − s_uj) − pénalité ; s_ui = b_i + p_uᵀq_i', ['Triplets (u, i, j) : i positif, j tiré uniformément hors positifs.', 'g = σ(−Δ), mises à jour du cours (η = 0,05, λ = 0,01).'],
         model_run('bpr'), model='bpr', explain=model_explain('bpr')),
    Algo('warp', 'WARP', 6, 'Learning to Rank', 'Cherche un contraste qui viole la marge et pondère selon le rang estimé.',
         'r̃ ≈ ⌊M/T⌋ ; L(r̃) = Σ_{t≤r̃} 1/t ; hinge max(0, 1 − Δ) pondérée par L', ['Tirages uniformes jusqu’à 1 + s_uj > s_ui.', 'Budget de 100 tirages.'],
         model_run('warp'), model='warp', explain=model_explain('warp')),
    Algo('ltr_pointwise', 'Pointwise (régression logistique)', 6, 'Learning to Rank', 'Classe chaque candidat indépendamment.',
         'ℓ = −y log σ(s) − (1 − y) log(1 − σ(s))', ['Candidats : contenu ∪ CF ∪ popularité.', '13 caractéristiques (scores, popularité, genres…).', 'Labels : notes ≥ 4 de la période suivante.'],
         ranking.rerank('pointwise'), model='rankers'),
    Algo('ltr_pairwise', 'Pairwise (logistique sur les paires)', 6, 'Learning to Rank', 'Apprend une différence de scores entre un positif et un négatif.',
         'ℓ(Δ) = log(1 + exp(−Δ)), Δ = s(u,i) − s(u,j)', ['20 négatifs par positif dans chaque liste.', 'Modèle linéaire sans constante.'],
         ranking.rerank('pairwise'), model='rankers'),
    Algo('ltr_listnet', 'Listwise (ListNet top-one)', 6, 'Learning to Rank', 'Compare des distributions sur toute la liste.',
         'P_y = softmax(y), P_s = softmax(s) ; ℓ = −Σ P_y log P_s ; ∂ℓ/∂s = P_s − P_y', ['Labels gradués 0/1/2.', 'Descente de gradient sur un score linéaire.'],
         ranking.rerank('listnet'), model='rankers'),
    Algo('lambdamart', 'LambdaMART', 6, 'Learning to Rank', 'Arbres boostés guidés par l’impact sur NDCG.',
         'w_ij = |ΔNDCG@K(i,j)| ; force_ij = σ(−(s_i − s_j)) w_ij', ['LightGBM, objectif lambdarank.', '250 arbres, taux 0,05.'],
         ranking.rerank('lambdamart'), model='rankers'),
    # ---------------- Chapter 7 ----------------
    Algo('hybrid_weighted', 'Fusion pondérée', 7, 'Hybrides', 'Combine contenu, collaboratif et popularité après normalisation.',
         'S(u,i) = Σ a_m w_m s̃_m / Σ a_m w_m', ['Min-max (ou z-score) par utilisateur et par composant.', 'Source constante désactivée.', 'Renormalisation locale quand un score manque (nouvel item).'],
         hybrid.weighted, {'w_content': P(0.5, 0.0, 1.0, 'Poids contenu'), 'w_cf': P(0.4, 0.0, 1.0, 'Poids collaboratif'), 'w_pop': P(0.1, 0.0, 1.0, 'Poids popularité'),
                           'cf': CF, 'normalization': C('minmax', ['minmax', 'zscore'], 'Normalisation')}, explain=hybrid_explain),
    Algo('hybrid_switching', 'Commutation (switching)', 7, 'Hybrides', 'Contenu si peu d’historique, collaboratif sinon.',
         'moteur = contenu si |H⁺_u| < τ, sinon CF', ['Règle explicite et explicable.'],
         hybrid.switching, {'threshold': P(10, 0, 100, 'Seuil τ'), 'cf': CF}),
    Algo('hybrid_adaptive', 'Poids adaptés au profil', 7, 'Hybrides', 'Le collaboratif gagne du poids quand l’historique grandit.',
         'g(n) = n/(n + τ) ; w_CF = 0,9 g ; w_contenu = 0,9 (1 − g) ; w_pop = 0,1', ['τ = 5 : n = 5 donne g = 0,5.', 'Renormalisation des composants manquants.'],
         hybrid.adaptive, {'tau': P(5.0, 0.5, 100.0, 'τ', step=0.5), 'cf': CF}, explain=hybrid_explain),
    Algo('hybrid_rrf', 'Reciprocal Rank Fusion (RRF)', 7, 'Hybrides', 'Fusionne les rangs quand les scores ne sont pas comparables.',
         'RRF(i) = Σ_m 1 / (k + r_m(i))', ['Listes : contenu, ALS implicite, item-KNN, popularité.', 'Une absence contribue 0.'],
         hybrid.rrf, {'k': P(60, 0, 500, 'k'), 'depth': P(100, 10, 500, 'Profondeur des listes', step=10)}),
    Algo('hybrid_cascade', 'Cascade', 7, 'Hybrides', 'Le contenu départage des candidats jugés équivalents par le CF.',
         'tri par (⌊r̂_CF / pas⌋ décroissant, score contenu décroissant)', ['Étage 1 : note prédite item-KNN, regroupée par paliers.', 'Étage 2 : similarité de contenu.'],
         hybrid.cascade, {'step': P(0.25, 0.05, 1.0, 'Pas des paliers')}),
    Algo('hybrid_stacking', 'Combinaison apprise (stacking, poids positifs)', 7, 'Hybrides', 'Apprend les poids de fusion sur une période distincte.',
         'S(u,i) = h_θ(contenu, sémantique, item-KNN, ALS implicite, popularité), θ ≥ 0', ['Générateurs entraînés sans la période de labels (pas de fuite).', 'Régression logistique à poids positifs.'],
         ranking.rerank('stacking'), model='rankers'),
    Algo('hybrid_pipeline', 'Génération de candidats → LambdaMART → MMR', 7, 'Hybrides', 'Le moteur complet : rappel, classement, puis règles finales.',
         'C = C_contenu ∪ C_CF ∪ C_pop ; classement LambdaMART ; MMR', ['Union des générateurs (rappel borné par les candidats).', 'Classement appris.', 'Diversification finale.'],
         hybrid.pipeline, {'lambda': P(0.8, 0.0, 1.0, 'λ MMR'), 'pool': P(60, 10, 200, 'Candidats MMR', step=10), 'k_final': P(20, 5, 40, 'Taille finale')}, model='rankers'),
    # ---------------- Chapters 8–10 (simplified) ----------------
    Algo('ncf', 'NeuMF (NCF)', 8, 'Neuronaux', 'GMF + MLP sur des embeddings utilisateur et item.',
         'ŷ = σ(hᵀ[p_u ⊙ q_i ; MLP([p′_u ; q′_i])])', ['4 négatifs tirés par positif, perte BCE.', 'Embeddings 16 (GMF) et 32 (MLP), couches 64-32-16.'],
         model_run('ncf'), model='ncf', simplified=True),
    Algo('two_tower', 'Two-Tower (retrieval)', 8, 'Neuronaux', 'Deux tours produisent des vecteurs comparés par produit scalaire.',
         's(u,i) = ⟨f_u(historique), g_i(contenu, genres, id)⟩, softmax sur le batch', ['Tour item : embedding sémantique + genres + id.', 'Tour utilisateur : moyenne de l’historique (gère les nouveaux profils).'],
         model_run('two_tower'), model='two_tower', simplified=True),
    Algo('markov', 'Chaîne de Markov d’ordre 1', 9, 'Séquentiels', 'Que regarde-t-on juste après ces titres ?',
         'score(i) = Σ_l 0,5^l P(i | j_l), P(i|j) = n_{j→i} / n_{j→·}', ['Transitions entre interactions consécutives.', 'Les derniers titres comptent le plus.'],
         model_run('markov'), {'order': P(3, 1, 10, 'Titres récents pris en compte')}, model='markov', simplified=True),
    Algo('sasrec', 'Transformer séquentiel (SASRec simplifié)', 9, 'Séquentiels', 'Auto-attention causale sur les 50 derniers titres.',
         'h_t = Transformer(e_{i_1} + pos_1, …, e_{i_t} + pos_t) ; P(i_{t+1}) = softmax(h_t E)', ['2 couches, 2 têtes, dimension 64.', 'Prédiction du prochain titre, entropie croisée.'],
         model_run('sasrec'), model='sasrec', simplified=True),
    Algo('lightgcn', 'LightGCN', 10, 'Graphes', 'Propage les embeddings sur le graphe spectateurs–titres.',
         'e^(k+1) = D^(−½) A D^(−½) e^(k) ; e = moyenne des couches ; perte BPR', ['3 couches, dimension 64.', 'Nouveau profil : moyenne des titres de son historique.'],
         model_run('lightgcn'), model='lightgcn', simplified=True),
]
REGISTRY = {a.id: a for a in ALGOS}


def run(algo_id, ctx, env, overrides=None):
    algo = REGISTRY[algo_id]
    p = algo.defaults(overrides)
    out = algo.run(ctx, env, p)
    return algo, p, out if out is not None else Out()

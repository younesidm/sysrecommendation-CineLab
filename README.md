# CinéLab — plateforme de films et séries pilotée par des algorithmes de recommandation

> Projet réalisé dans le cadre du cours **« Algorithmes de recommandation »**
> (support de cours : https://recsys-theta.vercel.app/).

CinéLab est une plateforme de streaming de démonstration (catalogue réel de 2 469 films et séries, affiches, résumés
et bandes-annonces) dont **chaque sélection est calculée en direct par un algorithme du cours** et **explique pourquoi
elle recommande chaque titre**. Les 44 algorithmes des chapitres 2 à 7, ainsi que des versions simplifiées des
chapitres 8 à 10, sont implémentés, entraînés sur les données MovieLens, évalués hors ligne et testables dans l’interface.

---

## Sommaire

1. [Accès rapide et comptes de démonstration](#1-accès-rapide-et-comptes-de-démonstration)
2. [Fonctionnalités principales](#2-fonctionnalités-principales)
3. [Architecture](#3-architecture)
4. [Installation](#4-installation)
5. [Configuration](#5-configuration)
6. [Guide d’utilisation : interface spectateurs](#6-guide-dutilisation--interface-spectateurs)
7. [Guide d’utilisation : panneau d’administration](#7-guide-dutilisation--panneau-dadministration)
8. [Algorithmes implémentés](#8-algorithmes-implémentés)
9. [Évaluation hors ligne](#9-évaluation-hors-ligne)
10. [Données et sources](#10-données-et-sources)
11. [Structure du projet](#11-structure-du-projet)
12. [API](#12-api)
13. [Tests](#13-tests)
14. [Limites et choix de simplification](#14-limites-et-choix-de-simplification)
15. [Dépannage](#15-dépannage)

---

## 1. Accès rapide et comptes de démonstration

Une fois l’application lancée (voir [Installation](#4-installation)) :

| Espace | Adresse | Accès |
|---|---|---|
| **Interface spectateurs** | http://localhost:8020 | choix d’un profil, sans mot de passe |
| **Panneau d’administration** | http://localhost:8020/admin | mot de passe administrateur : cinelab-admin

### Comptes de démonstration

| Compte | Où | Identifiant | Mot de passe |
|---|---|---|---|
| **Administrateur** | http://localhost:8020/admin | *aucun* (mot de passe seul) | **`cinelab-admin`** |
| Inès | interface spectateurs | cliquer sur le profil « Inès » | *aucun* |
| Karim | interface spectateurs | cliquer sur le profil « Karim » | *aucun* |
| Léa | interface spectateurs | cliquer sur le profil « Léa » | *aucun* |
| Sam | interface spectateurs | cliquer sur le profil « Sam » | *aucun* |

- L’administration est protégée par un **mot de passe unique**, sans nom d’utilisateur. La session dure 12 heures, dans l’onglet du navigateur.
- L’interface spectateurs fonctionne avec des **profils** (comme sur une plateforme de streaming familiale) : on choisit un profil, sans
  mot de passe. Les quatre profils de démonstration sont de **vrais spectateurs MovieLens**, choisis automatiquement pour leurs goûts contrastés,
  avec tout leur historique de notes :

  | Profil | Spectateur MovieLens | Goûts dominants | Titres déjà notés |
  |---|---|---|---|
  | Inès | n° 265 | science-fiction | 139 |
  | Karim | n° 564 | comédies, romance | 113 |
  | Léa | n° 20 | animation, famille | 207 |
  | Sam | n° 553 | policier, thriller | 72 |

- **« + Nouveau profil »** crée un spectateur sans historique : c’est le cas du **démarrage à froid**, utile pour voir les algorithmes s’adapter
  au fil des avis.
- La base PostgreSQL (`cinelab` / `cinelab-local-only`) n’est pas exposée hors des conteneurs ; ces valeurs ne servent qu’en interne.

> L’application n’écoute que sur `127.0.0.1` (votre machine). Les mots de passe ci-dessus sont des valeurs de démonstration locales :
> changez-les avant toute mise en ligne (voir [Configuration](#5-configuration)).

### Parcours de démonstration (5 minutes)

1. Ouvrir http://localhost:8020 et choisir **Inès**. L’accueil affiche une douzaine de sélections ; chaque titre indique *pourquoi*
   il est proposé, et chaque rangée porte une étiquette verte (ex. `ch.07 · Poids adaptés au profil →`) qui ouvre l’algorithme correspondant.
2. Ouvrir une fiche (clic sur une affiche), lancer la **bande-annonce**, puis donner un avis **▲ J’aime / ♥ J’adore**. Revenir à l’accueil :
   la rangée « Parce que vous avez aimé… » et les recommandations ont changé.
3. Menu **Lab des algorithmes** → **Comparer deux algorithmes** : par exemple *Popularité* contre *Moyenne bayésienne* ; les titres communs
   sont surlignés et le recouvrement (Jaccard) est calculé.
4. Onglet **Classement** : résultats de l’évaluation hors ligne (NDCG@10, précision, rappel, couverture…).
5. Ouvrir http://localhost:8020/admin, se connecter avec **`cinelab-admin`**, puis dans **Algorithmes** désactiver un algorithme
   ou changer son paramètre par défaut, et dans **Page d’accueil** changer l’algorithme d’une rangée : l’effet est immédiat côté spectateurs.

---

## 2. Fonctionnalités principales

### Interface spectateurs (`/`)

| Fonction | Détail |
|---|---|
| Profils | 4 profils MovieLens + création de profils (nom, avatar, jusqu’à 8 genres préférés) |
| Accueil personnalisé | 13 types de rangées, chacune produite par un algorithme ; bandeau « À la une » avec bande-annonce muette |
| Explications | chaque titre affiche la raison de sa recommandation (voisins, genres communs, facteurs latents, popularité…) |
| Fiche détaillée | résumé, distribution, pourcentage d’affinité prédit (factorisation SGD), titres « vus par les mêmes spectateurs » (co-occurrences) et « au contenu proche » (TF-IDF) |
| Avis et signaux | trois niveaux d’avis (pas pour moi / j’aime / j’adore) ; bandes-annonces lues et ajouts à « Ma liste » comme feedback implicite |
| Apprentissage en direct | une nouvelle interaction modifie immédiatement les recommandations du profil |
| Films / Séries | sélections par type, filtres par genre (classement par moyenne bayésienne) |
| Recherche | hybride TF-IDF + plongements sémantiques multilingues (« voyage dans le temps », « mafia », « robot »…) |
| **Lab des algorithmes** | *Essayer* un algorithme sur un profil en changeant ses paramètres (formule, étapes, détails du calcul) ; *Comparer* deux algorithmes côte à côte ; *Bandits* (statistiques en direct, simulation de regret) ; *Classement* (évaluation hors ligne) |

### Panneau d’administration (`/admin`)

| Page | Rôle |
|---|---|
| Tableau de bord | indicateurs (catalogue, algorithmes actifs, modèles prêts, profils), activité des 7 derniers jours, dernières interactions, points à surveiller |
| Contenu | recherche et filtres ; **modifier** une fiche (titre, résumé, bande-annonce YouTube, affiche, image) avec retour à l’origine ; **retirer** un titre de toute la plateforme ; **mettre à la une** (sélection de la rédaction, ordonnable) |
| Page d’accueil | ordre, titre, algorithme et activation de chaque rangée de l’accueil des spectateurs |
| Profils | historique et activité de chaque profil ; effacer un historique ; supprimer un profil créé |
| Algorithmes | activer / désactiver chacun des 44 algorithmes ; régler ses paramètres par défaut ; voir où il est utilisé ; le tester |
| Entraînement | état des 13 modèles, courbes d’apprentissage, journal, réentraînement avec les nouvelles interactions |
| Évaluation | lancer l’évaluation hors ligne sur une sélection d’algorithmes (résultat publié dans le *Classement* des spectateurs) |
| Bandits | choisir la politique (ε-greedy, UCB1, Thompson) de la rangée « À découvrir », statistiques, remise à zéro, simulation |
| Données | statistiques du jeu de données, découpage d’évaluation, vérification des bandes-annonces lisibles depuis le navigateur |

Les réglages de l’administration sont enregistrés en base et s’appliquent **immédiatement** aux spectateurs.

---

## 3. Architecture

```
                 Navigateur
       ┌──────────────┴──────────────┐
       │  /            │   /admin    │   React 19 + TypeScript (Vite)
       │  spectateurs  │   admin     │   une seule application, deux espaces
       └──────────────┬──────────────┘
                      │ HTTP  (127.0.0.1:8020)
              ┌───────▼────────┐
              │  web : nginx   │  sert l’interface, relaie /api/* vers l’API
              └───────┬────────┘
                      │ /api/*
              ┌───────▼─────────────────────────────────────────────┐
              │  api : FastAPI (Python 3.12)                        │
              │  ├─ main.py        routes spectateurs + /admin/*    │
              │  ├─ engine.py      historiques en direct, entraîne- │
              │  │                 ment en arrière-plan, bandits    │
              │  ├─ algos/         44 algorithmes (registre)        │
              │  ├─ features.py    TF-IDF, plongements sémantiques  │
              │  └─ evaluation.py  évaluation hors ligne            │
              └───────┬───────────────────────────┬─────────────────┘
                      │                           │
          ┌───────────▼──────────┐   ┌────────────▼───────────────┐
          │ db : PostgreSQL 17   │   │ fichiers                   │
          │ profils, avis,       │   │ data/catalog.json (fiches) │
          │ événements, listes,  │   │ data/ratings.csv (notes)   │
          │ réglages admin       │   │ volume state (cache modèle)│
          └──────────────────────┘   └────────────────────────────┘
```

| Service | Technologie | Rôle |
|---|---|---|
| `web` | nginx + build Vite (React 19, TypeScript 5.8) | interface, proxy `/api/` |
| `api` | FastAPI 0.115, NumPy, SciPy, scikit-learn, LightGBM, PyTorch (CPU), Sentence-Transformers | algorithmes, entraînement, évaluation, administration |
| `db` | PostgreSQL 17 | données produites par l’application et réglages d’administration |

**Fonctionnement d’une recommandation.**
1. Le profil choisi est converti en *contexte* : son historique MovieLens éventuel + ses interactions dans l’application (avis, lectures, liste),
   lues **en direct** en mémoire, ce qui permet une adaptation immédiate.
2. L’algorithme (identifiant du registre `algos/registry.py`) calcule un score pour chaque titre, avec les paramètres
   *du cours* < *réglés par l’administrateur* < *choisis dans le Lab*.
3. Les titres déjà vus et les titres retirés par l’administration sont exclus, puis le top-k est renvoyé avec une explication par titre.

**Entraînement.** Au démarrage, l’API entraîne en arrière-plan 13 modèles (factorisations, BPR/WARP, LightGBM pour le
Learning to Rank, modèles neuronaux) : environ **15 à 25 minutes** sur un portable. L’application est utilisable tout de suite ; les rangées qui
dépendent d’un modèle apparaissent quand il est prêt (barre de progression en bas du menu). Les statistiques globales (popularité,
similarités, voisins) sont recalculées quelques secondes après chaque nouvelle interaction.

**Deux jeux de données.** *Complet* (service des recommandations) et *découpage temporel 80/20* (évaluation hors ligne et apprentissage des
modèles de classement sur une autre moitié des spectateurs, sans fuite d’information).

---

## 4. Installation

### Prérequis

| Élément | Version / valeur |
|---|---|
| Docker Desktop (Windows, macOS) ou Docker Engine + Compose v2 (Linux) | récent |
| Mémoire vive disponible pour Docker | 4 Go conseillés |
| Espace disque | ≈ 3 Go (image API ≈ 2 Go, modèle de langue ≈ 0,5 Go) |
| Connexion Internet | au premier lancement (images Docker, dépendances, modèle de plongements) et pour afficher affiches et bandes-annonces |

Aucune installation de Python ou de Node.js n’est nécessaire : tout est construit dans les conteneurs.

### Lancer

```powershell
cd C:\sysrecomandation-main\cinelab
```

```powershell
docker compose up --build -d
```

Puis ouvrir **http://localhost:8020** (spectateurs) ou **http://localhost:8020/admin** (administration).

- **Premier lancement** : la construction de l’image API prend plusieurs minutes (PyTorch CPU). Au démarrage, le serveur télécharge le modèle
  `paraphrase-multilingual-MiniLM-L12-v2` (≈ 500 Mo, mis en cache dans le volume `state`), puis entraîne les modèles en arrière-plan.
- Si la page affiche « Démarrage du serveur… », l’API charge le catalogue : la page se met à jour seule.

### Vérifier

```powershell
docker compose ps
```

```powershell
curl.exe -s http://localhost:8020/api/health
```

La réponse attendue est `{"status":"ok"}`. La progression de l’entraînement est visible dans l’administration (**Entraînement**) ou via :

```powershell
docker compose logs -f api
```

### Arrêter, réinitialiser

| Action | Commande |
|---|---|
| Arrêter (données conservées) | `docker compose down` |
| Redémarrer | `docker compose up -d` |
| Tout effacer (profils créés, avis, réglages admin, cache du modèle) | `docker compose down -v` |

---

## 5. Configuration

La configuration se fait dans [`compose.yaml`](compose.yaml).

| Paramètre | Où | Valeur par défaut | Rôle |
|---|---|---|---|
| `CINELAB_ADMIN_PASSWORD` | service `api` | `cinelab-admin` | mot de passe du panneau d’administration (vide = administration désactivée) |
| `DATABASE_URL` | service `api` | `postgresql+psycopg://cinelab:cinelab-local-only@db:5432/cinelab` | connexion à la base |
| `POSTGRES_PASSWORD` | service `db` | `cinelab-local-only` | mot de passe de la base (à changer aussi dans `DATABASE_URL`) |
| port publié | service `web` | `127.0.0.1:8020:80` | adresse de l’application ; remplacer `8020` si le port est pris |
| `CINELAB_STATE` | image `api` | `/var/lib/cinelab` | cache du modèle de langue et des plongements (volume `state`) |

**Changer le mot de passe administrateur** : modifier la ligne `CINELAB_ADMIN_PASSWORD` de `compose.yaml`, puis recréer l’API
(les modèles se réentraînent en arrière-plan) :

```powershell
docker compose up -d api
```

Les autres réglages fonctionnels (algorithmes actifs, paramètres par défaut, rangées de l’accueil, contenu, politique de bandit) se font
**dans le panneau d’administration**, sans redémarrage.

---

## 6. Guide d’utilisation : interface spectateurs

**Choisir un profil.** La page d’accueil présente le projet et la liste des profils. « Gérer les profils » permet de modifier ou
supprimer un profil créé ; les profils MovieLens sont verrouillés. Le lien « Administration » mène au panneau d’administration.

**Accueil.** Le menu de gauche donne accès à *Accueil*, *Films*, *Séries*, *Ma liste* et au *Lab des algorithmes* ; la recherche est
en haut du menu. L’accueil contient :

| Rangée (par défaut) | Algorithme | Chapitre |
|---|---|---|
| Recommandé pour vous | pipeline candidats → LambdaMART → MMR (hybride adaptatif tant que le modèle n’est pas prêt) | 7 |
| La sélection de la rédaction | titres choisis par l’administrateur | — |
| Top 10 cette semaine | tendance à décroissance exponentielle | 2 |
| Parce que vous avez aimé « … » | co-occurrences (cosinus) | 4 |
| Les spectateurs comme vous ont aimé | User-KNN (Pearson) | 4 |
| À découvrir : séries | bandit multi-bras (Thompson par défaut) | 2 |
| Dans la continuité de vos derniers titres | SASRec simplifié | 9 |
| Séries pour vous | plongements sémantiques | 3 |
| Les mieux notés | moyenne bayésienne | 2 |
| Vous pourriez aussi aimer | factorisation SGD | 5 |
| Hors des sentiers battus | contenu + MMR | 3 |
| *Genre* : notre sélection (×2) | fusion pondérée | 7 |
| Populaires sur CinéLab | popularité | 2 |

Cliquer sur l’étiquette verte d’une rangée ouvre l’algorithme dans le Lab.

**Fiche d’un titre.** Clic sur une affiche → panneau latéral : bande-annonce, « Ma liste », avis en trois niveaux, résumé,
fiche technique, titres proches. Les bandes-annonces sont des vidéos YouTube officielles référencées par Wikidata ; si l’ayant droit
interdit la lecture intégrée dans votre pays, un lien « Regarder sur YouTube » est proposé.

**Lab des algorithmes.**

| Onglet | Utilisation |
|---|---|
| Essayer un algorithme | choisir un algorithme (liste par chapitre), lire sa formule et ses étapes, régler ses paramètres, choisir le profil et le catalogue (films / séries), **Lancer** : top 20 avec score, explication et détails du calcul |
| Comparer deux algorithmes | deux listes top 10 côte à côte sur le même profil ; titres communs surlignés (A∩B) et indice de Jaccard |
| Bandits | bras, affichages, clics, estimations et indices UCB / Beta de la rangée « À découvrir » ; simulation du regret cumulé des quatre politiques |
| Classement | tableau de la dernière évaluation hors ligne, triable par métrique, avec graphique |

Seuls les algorithmes activés par l’administration sont proposés aux spectateurs.

---

## 7. Guide d’utilisation : panneau d’administration

Ouvrir http://localhost:8020/admin et saisir le mot de passe **`cinelab-admin`**. « Voir le site » ouvre l’interface spectateurs dans un
nouvel onglet ; « Se déconnecter » ferme la session.

| Page | Comment l’utiliser |
|---|---|
| **Tableau de bord** | les cartes mènent aux pages correspondantes ; la liste « Signaux à surveiller » signale les bandes-annonces bloquées, les titres sans visuel, la politique de bandit et le meilleur algorithme de la dernière évaluation |
| **Contenu** | rechercher (titre français, original ou identifiant), filtrer par type et par état (à la une, retirés, modifiés, vidéo bloquée, sans vidéo, sans affiche). **Modifier** ouvre le formulaire : titre, résumé, lien YouTube (aperçu immédiat), affiche et image en `https://` ; « Revenir à l’origine » annule les modifications. **Retirer** exclut le titre des recommandations, de la recherche et des fiches ; **Une** l’ajoute à la sélection de la rédaction (ordre réglable avec ▲ ▼ dans le filtre « Sélection de la rédaction ») |
| **Page d’accueil** | ▲ ▼ pour l’ordre, champ texte pour le titre (`{title}` et `{genre}` sont remplacés automatiquement), liste déroulante pour l’algorithme, interrupteur pour afficher / masquer ; **Enregistrer**, ou « Composition d’origine » |
| **Profils** | « Effacer l’historique » (avis, lectures et liste dans l’application ; l’historique MovieLens est conservé) ; « Supprimer » pour un profil créé |
| **Algorithmes** | interrupteur *Actif* par algorithme (un algorithme désactivé disparaît de l’accueil et du Lab des spectateurs) ; « Régler et tester » : curseurs des paramètres par défaut de la plateforme, « Valeurs du cours » pour revenir aux valeurs d’origine, puis essai immédiat sur un profil |
| **Entraînement** | état de chaque modèle, courbe d’apprentissage, journal ; « Réentraîner avec les nouvelles interactions » |
| **Évaluation** | cocher les algorithmes, choisir k et le nombre de spectateurs testés, lancer ; le résultat devient le *Classement* public |
| **Bandits** | cliquer sur une politique pour l’activer ; « Remettre les statistiques à zéro » ; simulation du regret |
| **Données** | statistiques ; « Vérifier les bandes-annonces » teste chaque vidéo dans le navigateur et retire du bandeau celles qui sont bloquées |

Toutes les actions destructives (effacer, supprimer, remettre à zéro) demandent une confirmation.

---

## 8. Algorithmes implémentés

44 algorithmes, tous décrits dans le registre [`backend/app/algos/registry.py`](backend/app/algos/registry.py) (nom, formule, étapes,
paramètres, explication). La colonne *Modèle* indique ceux qui nécessitent un entraînement.

| Ch. | Thème | Algorithmes | Fichier | Modèle |
|---|---|---|---|---|
| 2 | Baselines, tendances, bandits | popularité, moyenne brute, moyenne bayésienne, taux d’appréciation lissé (Beta–Bernoulli), fenêtre glissante, décroissance exponentielle, accélération de tendance, ε-greedy, UCB1, Thompson Sampling | `algos/baselines.py` | — |
| 3 | Contenu | TF-IDF + profil pondéré, TF-IDF + récence, Rocchio (préférences négatives), blocs pondérés texte / genres / attributs, plongements sémantiques (Sentence-Transformers), contenu + MMR | `algos/content.py`, `features.py` | — |
| 4 | Voisinage | User-KNN (Pearson + shrinkage), Item-KNN (cosinus ajusté), co-occurrences (cosinus binaire, Jaccard, lift) | `algos/neighbors.py` | — |
| 5 | Factorisation | biais seuls (μ + b_u + b_i), MF biaisée SGD, MF biaisée ALS, SVD avec imputation, ALS implicite (préférence + confiance) | `algos/factorization.py` | oui |
| 6 | Learning to Rank | BPR-MF, WARP, pointwise (régression logistique), pairwise, listwise (ListNet), LambdaMART (LightGBM) | `algos/ranking.py` | oui |
| 7 | Hybrides | fusion pondérée, commutation, poids adaptés au profil, Reciprocal Rank Fusion, cascade, stacking, pipeline candidats → LambdaMART → MMR | `algos/hybrid.py` | partiel |
| 8 | Neuronal *(simplifié)* | NeuMF (NCF), Two-Tower | `algos/neural.py` | oui |
| 9 | Séquentiel *(simplifié)* | chaîne de Markov d’ordre 1, SASRec | `algos/neural.py` | oui |
| 10 | Graphes *(simplifié)* | LightGCN | `algos/neural.py` | oui |

Les chapitres 8 à 10 sont des versions **réduites** (petites dimensions, peu d’époques, CPU) destinées à illustrer le principe dans un temps
d’entraînement raisonnable.

---

## 9. Évaluation hors ligne

Code : [`backend/app/evaluation.py`](backend/app/evaluation.py).

**Protocole.**
- Découpage **temporel** 80/20 de l’historique de chaque spectateur MovieLens : les modèles sont entraînés sur le « passé » uniquement.
- Un titre est pertinent s’il est noté ≥ 4 dans le « futur ».
- Les spectateurs testés sont disjoints de ceux qui servent à apprendre les modèles de classement (pas de fuite).
- Métriques : Précision@k, Rappel@k, NDCG@k, MAP@k, taux de succès, couverture du catalogue, diversité intra-liste, nouveauté, RMSE / MAE
  (algorithmes qui prédisent une note), temps de calcul par spectateur.

**Résultats** (150 spectateurs, k = 10, triés par NDCG@10) :

| Algorithme | Ch. | P@10 | R@10 | NDCG@10 | MAP@10 | Hit | Couverture | RMSE |
|---|---|---|---|---|---|---|---|---|
| Reciprocal Rank Fusion (RRF) | 7 | 0.096 | 0.089 | **0.127** | 0.063 | 0.513 | 0.142 | – |
| Candidats → LambdaMART → MMR | 7 | **0.097** | **0.101** | 0.123 | 0.059 | **0.533** | 0.188 | – |
| LambdaMART | 6 | 0.092 | 0.096 | 0.116 | 0.054 | 0.513 | 0.181 | – |
| BPR-MF | 6 | 0.085 | 0.080 | 0.105 | 0.049 | 0.460 | 0.129 | – |
| LightGCN | 10 | 0.085 | 0.080 | 0.104 | 0.051 | 0.427 | 0.090 | – |
| ALS implicite | 5 | 0.070 | 0.087 | 0.094 | 0.045 | 0.440 | 0.231 | – |
| Popularité | 2 | 0.062 | 0.052 | 0.082 | 0.039 | 0.340 | 0.027 | – |
| Moyenne bayésienne | 2 | 0.052 | 0.039 | 0.062 | 0.030 | 0.253 | 0.018 | – |
| TF-IDF + profil pondéré | 3 | 0.042 | 0.035 | 0.053 | 0.024 | 0.273 | 0.241 | – |
| Factorisation biaisée SGD | 5 | 0.016 | 0.012 | 0.020 | 0.007 | 0.133 | 0.075 | 0.849 |
| Item-KNN (cosinus ajusté) | 4 | 0.014 | 0.005 | 0.014 | 0.005 | 0.100 | **0.351** | 0.849 |

**Lecture.** Les approches de classement (Learning to Rank, BPR) et les hybrides dominent ; la popularité reste une référence difficile à
battre. Les modèles optimisés pour prédire une note (SGD, Item-KNN) ont une bonne RMSE mais classent mal : l’écart entre *prédiction de note*
et *classement top-k* vu en cours. Item-KNN et le contenu offrent en revanche la meilleure couverture du catalogue.

L’évaluation se relance depuis l’administration (**Évaluation**) ; le tableau à jour est visible dans le *Classement* des spectateurs.

---

## 10. Données et sources

| Donnée | Source | Volume |
|---|---|---|
| Notes | MovieLens *ml-latest-small* (GroupLens), films ayant au moins 10 notes ; dates recalées pour que la dernière note soit récente | `data/ratings.csv` |
| Fiches (titres français, réalisateurs, distribution, pays, durée, saisons) | Wikidata, reliée par l’identifiant IMDb de MovieLens | 2 269 films |
| Séries | les 200 séries les plus présentes sur Wikipédia (sans notes : démarrage à froid côté objet, servent aux bandits et au contenu) | 200 séries |
| Affiches et résumés | Wikipédia (français, sinon anglais) et Wikimedia Commons | 2 441 affiches |
| Bandes-annonces | identifiants YouTube de Wikidata (propriété P1651), vérifiés (existence, correspondance du titre). **Aucun film complet n’est diffusé** | 645 vidéos |

Le catalogue est déjà généré dans `backend/data/catalog.json`. Pour le régénérer (plusieurs heures, accès Internet requis), dans `backend/` :
`python -m app.prep --out data --raw data/raw`.

Les images et vidéos sont affichées depuis leurs sites d’origine (Wikimedia, YouTube), sous leurs licences respectives.

---

## 11. Structure du projet

```
cinelab/
├── compose.yaml                 services db, api, web ; mot de passe admin
├── README.md
├── backend/
│   ├── Dockerfile               Python 3.12, PyTorch CPU
│   ├── requirements*.txt
│   ├── data/
│   │   ├── catalog.json         catalogue préparé (fiches, affiches, bandes-annonces)
│   │   └── ratings.csv          notes MovieLens
│   ├── app/
│   │   ├── main.py              API : spectateurs, Lab, administration (/admin/*)
│   │   ├── engine.py            historiques en direct, entraînement, bandits, réglages admin
│   │   ├── core.py              catalogue, jeux de données, top-k
│   │   ├── db.py                modèle PostgreSQL (profils, avis, événements, liste, réglages)
│   │   ├── features.py          TF-IDF, plongements sémantiques
│   │   ├── evaluation.py        évaluation hors ligne
│   │   ├── prep.py              génération du catalogue (Wikidata, Wikipédia, YouTube)
│   │   └── algos/               baselines, content, neighbors, factorization, ranking,
│   │                            hybrid, neural, components, registry
│   └── tests/                   admin_check, smoke, sasrec_check, fake_catalog
└── frontend/
    ├── Dockerfile, nginx.conf   build Vite puis service nginx
    └── src/
        ├── main.tsx             aiguillage : / → App, /admin → Admin
        ├── App.tsx              interface spectateurs
        ├── Admin.tsx            panneau d’administration
        ├── Lab.tsx              Lab des algorithmes (partagé avec l’administration)
        ├── components.tsx       cartes, rangées, fiche, lecteur
        ├── api.ts, icons.tsx, styles.css
```

---

## 12. API

Toutes les routes sont servies sous `http://localhost:8020/api`.

| Groupe | Routes principales |
|---|---|
| Profils | `GET/POST /profiles`, `PATCH/DELETE /profiles/{id}` |
| Navigation | `GET /home?profile=`, `/browse`, `/titles/{id}`, `/search?q=`, `/genres` |
| Interactions | `POST /rate`, `/event`, `/list/toggle` ; `GET /list`, `/history` |
| Lab | `GET /lab/algorithms`, `POST /lab/run/{algo}`, `GET /lab/status`, `/lab/dataset`, `/lab/bandits`, `POST /lab/bandits/simulate`, `GET /lab/evaluate` |
| Administration | `POST /admin/login` puis, avec l’en-tête `Authorization: Bearer <jeton>` : `/admin/overview`, `/admin/titles…`, `/admin/featured`, `/admin/algorithms…`, `/admin/home-rows`, `/admin/retrain`, `/admin/evaluate`, `/admin/bandits/…`, `/admin/profiles…`, `/admin/logout` |

Exemple :

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8020/api/admin/login -ContentType 'application/json' -Body '{"password":"cinelab-admin"}'
```

---

## 13. Tests

| Test | Ce qu’il vérifie | Commande (depuis `cinelab/`) |
|---|---|---|
| `admin_check` | 32 vérifications de bout en bout de l’administration : authentification, modification / retrait / mise à la une, activation et réglage des algorithmes, rangées d’accueil, profils, bandits (base SQLite jetable) | `docker run --rm -u root -v ${PWD}/backend/tests:/app/tests cinelab-api sh -c "pip install -q httpx; python -m tests.admin_check"` |
| `smoke` | entraîne tous les modèles sur un petit catalogue fictif et exécute chaque algorithme pour un spectateur ancien et un nouveau | voir l’en-tête de `backend/tests/smoke.py` |
| `sasrec_check` | SASRec ne produit pas de valeurs NaN pour des historiques très courts | `docker run --rm -v ${PWD}/backend/tests:/app/tests cinelab-api python -m tests.sasrec_check` |

---

## 14. Limites et choix de simplification

- **Chapitres 8 à 10 simplifiés** : architectures réduites, entraînées sur CPU en quelques minutes.
- **Réentraînement à chaque démarrage** : les modèles ne sont pas sauvegardés sur disque ; prévoir 15 à 25 minutes avant que toutes les
  rangées soient disponibles.
- **Administration à mot de passe unique**, sans comptes nominatifs : suffisant pour une démonstration locale, pas pour une mise en production.
- **Profils sans mot de passe** côté spectateurs, par choix (fonctionnement « profils de foyer »).
- **Bandes-annonces** : certains ayants droit bloquent la lecture intégrée selon le pays ; ces vidéos restent accessibles par un lien YouTube.
- **Textes modifiés dans l’administration** : affichés immédiatement, mais pris en compte par TF-IDF et les plongements au prochain démarrage.

---

## 15. Dépannage

| Symptôme | Solution |
|---|---|
| Le port 8020 est déjà utilisé | remplacer `8020` dans `compose.yaml` (`ports`), puis `docker compose up -d web` |
| « Démarrage du serveur… » reste affiché | l’API démarre ; suivre `docker compose logs -f api` |
| Des rangées manquent sur l’accueil | modèles en cours d’entraînement (barre « Modèles : x/13 » dans le menu) |
| L’ancienne interface s’affiche après une mise à jour | rechargement forcé du navigateur : **Ctrl + F5** |
| « Mot de passe incorrect » dans l’administration | vérifier `CINELAB_ADMIN_PASSWORD` dans `compose.yaml`, puis `docker compose up -d api` |
| Recherche « sémantique » indisponible (LSA à la place) | le modèle de plongements n’a pas pu être téléchargé : vérifier l’accès Internet du conteneur, puis `docker compose restart api` |
| Repartir de zéro | `docker compose down -v` puis `docker compose up --build -d` |

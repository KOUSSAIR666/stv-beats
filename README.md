# STV-BEATS — Skip-Thought Vector and Bi-Encoder based Automatic Text Summarizer

**Réalisé par :** YAAKOUB OULHA · Mohamed KOUSSAIR · Mohamed ZAHAR — Master SDIA, NLP

Ré-implémentation complète et pédagogique de :

> M. Tomer, M. Kumar. *STV-BEATS: Skip Thought Vector and Bi-Encoder based Automatic Text Summarizer.*
> Knowledge-Based Systems 240 (2022) 108108. (`docs/Tomer_Kumar_2022_STV-BEATS.pdf`)

Le projet suit **le processus NLP du cours** (Chap. 1 → 3) :
`Données → Pré-traitement → Représentations vectorielles → Apprentissage → Évaluation`.
**Chaque étape est visible** dans un rapport HTML et dans une application interactive.
Il ajoute une contribution originale, **SkipFlow** (voir plus bas).

📄 **Rapport de projet complet : [`docs/Rapport_STV-BEATS.pdf`](docs/Rapport_STV-BEATS.pdf)**
🔎 **Rapport visuel pas à pas : [`outputs/report.html`](outputs/report.html)** (s'ouvre dans un navigateur)
🎤 **Présentation (soutenance) : [`docs/presentation/index.html`](docs/presentation/index.html)**. Ouvrez-la dans un navigateur ; ← → pour naviguer, F pour le plein écran, N pour les notes de l'oral.

Trois versions **déjà entraînées** sont livrées. Il n'y a **rien à ré-entraîner** :

| Version | Dossier | Données | Entraînement |
|---|---|---|---|
| **v3 (finale)** | `stv_beats_v3_resultats/models/` | 249 337 articles CNN + Daily Mail | Kaggle 2 × T4 |
| v2 | `stv_beats_v2_resultats/models/` | 100 000 articles CNN + Daily Mail | Kaggle 2 × T4 |
| v1 | `models/` | 20 000 articles CNN | Google Colab T4, 101 min |

L'application permet de choisir la version, de **comparer les trois sur un même texte** et d'afficher les résultats face aux chiffres publiés de l'article.
Le modèle de l'article lui-même n'est pas disponible (ni code ni poids publiés) ; « méthode de l'article » désigne notre ré-implémentation (δ = 1).

---

## Démarrage rapide (macOS et Windows)

Prérequis : **Python 3.10 à 3.12** ([python.org](https://www.python.org/downloads/)). Sous Windows, cochez « Add python.exe to PATH » pendant l'installation.

| Système | Lancement en un clic |
|---|---|
| **Windows** | double-clic sur **`lancer_windows.bat`** |
| **macOS** | double-clic sur **`lancer_mac.command`** (ou `bash lancer_mac.command` dans le Terminal) |

Au premier lancement, le script crée un environnement `.venv` et installe les dépendances (une seule fois, quelques minutes).
Il ouvre ensuite l'application dans le navigateur à l'adresse **http://localhost:8501**.

Installation manuelle, identique sur les deux systèmes :

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

Puis ouvrez http://localhost:8501.

Autres commandes :

```bash
python -m pytest tests                     # 11 tests : exemples chiffrés du cours
```

```bash
python run_pipeline.py evaluate            # ROUGE du modèle v1 (models/) → outputs/metrics.json
```

```bash
python run_pipeline.py report --demo 5     # rapport visuel d'un article → outputs/report.html
```

```bash
python run_pipeline.py all --quick --workdir demo_quick   # ré-entraînement de démo (600 articles) sans toucher au modèle livré
```

Pour ré-entraîner : v1 avec **`STV_BEATS_colab.ipynb`** (Google Colab), v2/v3 avec les notebooks de **`kaggle/`** (voir `kaggle/GUIDE_KAGGLE.md`).

---

## Résultats finaux (v3, 2 000 articles de test CNN/DM, ROUGE officiel F1 %)

| Système | R-1 | R-2 | R-Lsum |
|---|---|---|---|
| Lead-3 (baseline ; littérature : 40,34) | 40,43 | 17,66 | 36,50 |
| STV-BEATS + SkipFlow extractif | **40,26** | **17,48** | **36,35** |
| STV-BEATS extractif (méthode de l'article, δ = 1) | 36,28 | 14,40 | 32,59 |
| SkipFlow sans bonus de position | 36,00 | 14,24 | 32,36 |
| TF-IDF centroïde (méthode du cours) | 34,62 | 13,78 | 30,88 |
| STV-BEATS + SkipFlow abstractif | **37,44** | **13,44** | **30,83** |
| STV-BEATS abstractif (méthode de l'article) | 37,19 | 13,13 | 30,53 |
| *Article (publié)* | *45,53* | *23,52* | *39,10* |

- Nouveauté constante (SentNov ≡ 1) : **99,5 % (article) → 61 % (SkipFlow)**.
- Fidélité abstractive : **97,5 %** des mots générés sont présents dans la source.
- Notre abstractif se place entre ABS (35,46) et PGC (39,53). L'écart aux 45,53 publiés est discuté dans le rapport.
- Résultats v1 et v2, évolution et analyse critique : rapport PDF et onglet **Résultats** de l'application.

---

## Le pipeline, étape par étape

| # | Étape | Fichier | Cours / Article |
|---|-------|---------|-----------------|
| 0 | **Choix des données** : CNN/Daily Mail v3.0.0 (articles + highlights humains), EDA | `stvbeats/data.py` | Chap. 1 · §5.1 |
| 1 | **Nettoyage** : HTML, URL, en-têtes CNN/DM, emojis → texte, contractions, espaces | `preprocessing.py` | Chap. 2 · §4.1 |
| 2 | **Segmentation** (`sent_tokenize`) + **tokenisation** (`word_tokenize`), comparées à split / Treebank / WordPunct / Whitespace / spaCy | `preprocessing.py` | Chap. 2 |
| 3 | **Normalisation** : minuscules, ponctuation, stopwords ; **stemming** Porter vs **lemmatisation** spaCy ; filtre des phrases < 5 mots | `preprocessing.py` | Chap. 2 · §4.1 |
| 4 | **POS, dépendances (displacy), entités, word cloud** | `preprocessing.py` | Chap. 2 |
| 5 | **One-hot, BoW, TF-IDF** (formule du cours), **Word2Vec CBOW / Skip-gram from scratch**, cosinus | `representations.py` | Chap. 3 |
| 6 | **Skip-thought vectors** : uni-skip + bi-skip → combine-skip ; expansion du vocabulaire par CBOW | `skip_thought.py` | §4.2.1 |
| 7 | **Autoencodeur profond LSTM** : bottleneck D, D′ᵢ | `autoencoder.py` | §4.2.2, Eq. 1-2 |
| 8 | **Scores** SentRev, SentNov, FinalScore → résumé intermédiaire (≈ 1/3) | `extractive.py` | Eq. 3-5 |
| 9 | ★ **SkipFlow** (valeur ajoutée) | `skipflow.py` | — |
| 10 | **Bi-encodeur abstractif** : Bi-GRU, GRU secondaire à poids µ, décodeur GRU + attention, ré-encodage, beam search | `abstractive.py` | §4.3, Eq. 6-15 |
| 11 | **ROUGE-1/2/L** (implémentation propre, stemming Porter) | `evaluation.py` | §5 |

### Deux vues des tokens (choix justifié)

- **vue « article »** : stopwords supprimés + stems. Elle sert à One-hot / BoW / TF-IDF, exactement comme au §4.1.
- **vue « réseau »** : minuscules, sans ponctuation, stopwords **gardés**. Elle sert aux GRU/LSTM.

Un décodeur doit régénérer des phrases grammaticales ; supprimer *not*, *no* ou *the* casse la syntaxe.

---

## ★ Valeur ajoutée : SkipFlow

Trois constats sur l'article :

1. **δ = 1 neutralise la nouveauté.** Avec un cosinus ≤ 1, la condition `max Sim < δ` est toujours vraie. On a donc **SentNov ≡ 1 pour toutes les phrases** (mesuré : 99,98 %).
2. **Les décodeurs skip-thought sont jetés.** Pourtant, ils modélisent P(sⱼ | sᵢ), c'est-à-dire l'enchaînement du discours.
3. **La cohésion n'est pas modélisée.** L'article reconnaît que l'extractif « manque de cohésion ».

SkipFlow (`stvbeats/skipflow.py`) apporte les briques suivantes, **sans ré-entraînement** :

| Brique | Idée |
|---|---|
| **A. δ\* auto-calibré** | δ\* = μ + σ des similarités du document |
| **B. Matrice de transition PMI** | T[i,j] = ½[log P_next(sⱼ \| hᵢ) + log P_prev(sᵢ \| hⱼ)] − moyenne de la colonne j |
| **C. Sélection Flow-MMR** | score(c \| Sel) = (1−γ)(α·Rev + β·Nov\*) + γ·max_{s∈Sel} T̃[s→c] |
| **D. Provenance et fidélité** | chaque mot généré est relié à sa phrase source ; les mots absents de l'article sont signalés |

> À notre connaissance, la réutilisation des décodeurs skip-thought comme score de cohérence pour la sélection
> extractive n'apparaît ni dans STV-BEATS, ni dans SummCoder, ni dans DEATS. Une revue exhaustive reste à faire.

---

## Compatibilité macOS / Windows / Linux

- Toutes les lectures et écritures de fichiers sont en UTF-8 explicite, ce qui évite les erreurs cp1252 sous Windows.
- Les vecteurs CBOW sont au format word2vec binaire standard (`models/cbow_vectors.bin`), lisible avec NumPy 1.x comme 2.x.
- Le matériel est détecté automatiquement : CUDA (NVIDIA), MPS (Apple Silicon) ou CPU.
- Les ressources NLTK et le modèle spaCy `en_core_web_sm` se téléchargent automatiquement s'ils manquent.
- Vérifié sur macOS dans un environnement neuf (NumPy 2.5, torch 2.15, gensim 4.4) : 11/11 tests réussis, modèle chargé et inférence OK.

---

## Arborescence

```
README.md                  ce fichier
lancer_windows.bat         installation + lancement (Windows)
lancer_mac.command         installation + lancement (macOS)
requirements.txt           dépendances
app.py                     interface Streamlit
run_pipeline.py            CLI : train | evaluate | report | all
STV_BEATS_colab.ipynb      entraînement GPU sur Google Colab
stvbeats/
  config.py                hyper-paramètres (défaut 20 000 / quick / paper)
  data.py                  étape 0 : choix et chargement des données, EDA
  preprocessing.py         étapes 1-3 : nettoyage → tokenisation → normalisation
  representations.py       étape 4 : one-hot, BoW, TF-IDF, Word2Vec, vocabulaire
  skip_thought.py          skip-thought uni/bi/combine + expansion CBOW
  autoencoder.py           autoencodeur LSTM
  extractive.py            SentRev, SentNov, FinalScore
  skipflow.py              ★ valeur ajoutée
  abstractive.py           bi-encodeur GRU + attention + beam search + provenance
  evaluation.py            ROUGE
  pipeline.py              orchestration, points de reprise, sauvegarde
  report.py                rapport HTML visuel
tests/                     exemples chiffrés du cours (11 tests)
models/                    modèle v1 (stv_beats.pt, cbow_vectors.bin)
stv_beats_v2_resultats/    modèle v2 + métriques, logs, réglages
stv_beats_v3_resultats/    modèle v3 (final) + métriques, logs, réglages
kaggle/                    notebooks et guide d'entraînement Kaggle (v2, v3)
data/                      cache CNN/DM (20 000 + 300 articles) + 5 exemples hors-ligne
outputs/                   report.html, metrics.json, logs/ (entraînement et évaluation)
docs/                      Rapport_STV-BEATS.pdf, présentation, article de référence, sources LaTeX
```

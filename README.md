# STV-BEATS: Skip-Thought Vector and Bi-Encoder based Automatic Text Summarizer

**Authors:** Yaakoub Oulha · Mohamed Koussair · Mohamed Zahar (Master SDIA, NLP module, Moulay Ismail University)

A complete, pedagogical re-implementation of:

> M. Tomer, M. Kumar. *STV-BEATS: Skip Thought Vector and Bi-Encoder based Automatic Text Summarizer.*
> Knowledge-Based Systems 240 (2022) 108108.

The project follows the course NLP workflow (Chapters 1 to 3):
`Data → Preprocessing → Vector representations → Learning → Evaluation`.
Every step is visible in an HTML report and in an interactive Streamlit app.
It also adds an original contribution, **SkipFlow** (see below).

**Project documents**
- Full project report: [`docs/Rapport_STV-BEATS.pdf`](docs/Rapport_STV-BEATS.pdf) (in French)
- Step-by-step visual report: [`outputs/report.html`](outputs/report.html) (open in a browser)
- Defense presentation: [`docs/presentation/index.html`](docs/presentation/index.html) (open in a browser; arrow keys to navigate, F for full screen)

Three model versions were trained:

| Version | Folder | Data | Training |
|---|---|---|---|
| **v3 (final)** | `stv_beats_v3_resultats/` | 249,337 CNN + Daily Mail articles | Kaggle 2 × T4 |
| v2 | `stv_beats_v2_resultats/` | 100,000 CNN + Daily Mail articles | Kaggle 2 × T4 |
| v1 | `models/` | 20,000 CNN articles | Google Colab T4, 101 min |

The original paper does not publish code or weights, so "paper method" below means our re-implementation (δ = 1).

---

## Model files (not included in this repository)

The trained weights (`stv_beats.pt`, 217 to 321 MB each, and `cbow_vectors.bin`) and the 20,000-article cache are too large for GitHub, so they are **not in this repo**. The metrics, logs and HTML reports of every version are included.

To run the app you need a trained model, either:

1. **Retrain it:** v1 with [`STV_BEATS_colab.ipynb`](STV_BEATS_colab.ipynb) (Google Colab), v2/v3 with the notebooks in [`kaggle/`](kaggle/) (see [`kaggle/GUIDE_KAGGLE.md`](kaggle/GUIDE_KAGGLE.md)).
2. **Test the pipeline quickly** with a small demo training (600 articles):

```bash
python run_pipeline.py all --quick --workdir demo_quick
```

---

## Quick start

Requirements: **Python 3.10 to 3.12**. On Windows, tick "Add python.exe to PATH" during installation.

| System | One-click launch |
|---|---|
| **Windows** | double-click `lancer_windows.bat` |
| **macOS** | double-click `lancer_mac.command` (or `bash lancer_mac.command`) |

On first launch the script creates a `.venv` environment and installs the dependencies (a few minutes, once). The app then opens at **http://localhost:8501**.

Manual installation (same on both systems):

```bash
pip install -r requirements.txt
streamlit run app.py
```

Other commands:

```bash
python -m pytest tests                     # 11 tests: worked examples from the course
python run_pipeline.py evaluate            # ROUGE of the v1 model → outputs/metrics.json
python run_pipeline.py report --demo 5     # step-by-step report for one article → outputs/report.html
```

---

## Final results (v3, 2,000 CNN/DM test articles, official ROUGE F1 %)

| System | R-1 | R-2 | R-Lsum |
|---|---|---|---|
| Lead-3 (baseline; literature: 40.34) | 40.43 | 17.66 | 36.50 |
| STV-BEATS + SkipFlow extractive | **40.26** | **17.48** | **36.35** |
| STV-BEATS extractive (paper method, δ = 1) | 36.28 | 14.40 | 32.59 |
| SkipFlow without position bonus | 36.00 | 14.24 | 32.36 |
| TF-IDF centroid (course method) | 34.62 | 13.78 | 30.88 |
| STV-BEATS + SkipFlow abstractive | **37.44** | **13.44** | **30.83** |
| STV-BEATS abstractive (paper method) | 37.19 | 13.13 | 30.53 |
| *Paper (published)* | *45.53* | *23.52* | *39.10* |

- Constant novelty (SentNov ≡ 1): **99.5% (paper) → 61% (SkipFlow)**.
- Abstractive faithfulness: **97.5%** of generated words appear in the source article.
- Our abstractive model sits between ABS (35.46) and PGC (39.53). The gap to the published 45.53 is discussed in the report.
- Results for v1 and v2, the evolution across versions and a critical analysis are in the PDF report.

---

## The pipeline, step by step

| # | Step | File | Course / Paper |
|---|------|------|----------------|
| 0 | **Data choice:** CNN/Daily Mail v3.0.0 (articles + human highlights), EDA | `stvbeats/data.py` | Ch. 1 · §5.1 |
| 1 | **Cleaning:** HTML, URLs, CNN/DM headers, emojis → text, contractions, whitespace | `preprocessing.py` | Ch. 2 · §4.1 |
| 2 | **Segmentation** (`sent_tokenize`) and **tokenization** (`word_tokenize`), compared with split / Treebank / WordPunct / Whitespace / spaCy | `preprocessing.py` | Ch. 2 |
| 3 | **Normalization:** lowercasing, punctuation, stopwords; Porter **stemming** vs spaCy **lemmatization**; filter sentences under 5 words | `preprocessing.py` | Ch. 2 · §4.1 |
| 4 | **POS, dependencies (displacy), entities, word cloud** | `preprocessing.py` | Ch. 2 |
| 5 | **One-hot, BoW, TF-IDF**, **Word2Vec CBOW / Skip-gram from scratch**, cosine similarity | `representations.py` | Ch. 3 |
| 6 | **Skip-thought vectors:** uni-skip + bi-skip → combine-skip; vocabulary expansion with CBOW | `skip_thought.py` | §4.2.1 |
| 7 | **Deep LSTM autoencoder:** bottleneck D, D′ᵢ | `autoencoder.py` | §4.2.2, Eq. 1-2 |
| 8 | **Scores** SentRev, SentNov, FinalScore → intermediate summary (≈ 1/3) | `extractive.py` | Eq. 3-5 |
| 9 | ★ **SkipFlow** (our contribution) | `skipflow.py` | — |
| 10 | **Abstractive bi-encoder:** Bi-GRU, secondary GRU with µ weights, GRU decoder + attention, re-encoding, beam search | `abstractive.py` | §4.3, Eq. 6-15 |
| 11 | **ROUGE-1/2/L** (own implementation, Porter stemming) | `evaluation.py` | §5 |

### Two token views

- **"Paper" view:** stopwords removed and stemmed. Used for One-hot / BoW / TF-IDF, as in §4.1 of the paper.
- **"Network" view:** lowercased, no punctuation, stopwords **kept**. Used for the GRU/LSTM models, because a decoder must regenerate grammatical sentences and removing *not*, *no* or *the* breaks the syntax.

---

## ★ Our contribution: SkipFlow

Three observations about the paper:

1. **δ = 1 neutralizes novelty.** With cosine ≤ 1, the condition `max Sim < δ` is always true, so **SentNov ≡ 1 for every sentence** (measured: 99.98%).
2. **The skip-thought decoders are thrown away,** although they model P(sⱼ | sᵢ), i.e. the flow of the discourse.
3. **Cohesion is not modeled.** The paper itself admits that extractive summaries "lack cohesion".

SkipFlow (`stvbeats/skipflow.py`) adds the following, **without retraining**:

| Component | Idea |
|---|---|
| **A. Auto-calibrated δ\*** | δ\* = μ + σ of the document's similarities |
| **B. PMI transition matrix** | T[i,j] = ½[log P_next(sⱼ \| hᵢ) + log P_prev(sᵢ \| hⱼ)] − column mean of j |
| **C. Flow-MMR selection** | score(c \| Sel) = (1−γ)(α·Rev + β·Nov\*) + γ·max_{s∈Sel} T̃[s→c] |
| **D. Provenance and faithfulness** | every generated word is linked to its source sentence; words absent from the article are flagged |

> To our knowledge, reusing skip-thought decoders as a coherence score for extractive selection does not appear in STV-BEATS, SummCoder or DEATS. An exhaustive literature review remains to be done.

---

## Compatibility

- File reads and writes use explicit UTF-8, which avoids cp1252 errors on Windows.
- CBOW vectors use the standard binary word2vec format (NumPy 1.x and 2.x).
- Hardware is detected automatically: CUDA (NVIDIA), MPS (Apple Silicon) or CPU.
- NLTK resources and the spaCy `en_core_web_sm` model are downloaded automatically if missing.

---

## Repository structure

```
README.md                  this file
lancer_windows.bat         install + launch (Windows)
lancer_mac.command         install + launch (macOS)
requirements.txt           dependencies
app.py                     Streamlit interface
run_pipeline.py            CLI: train | evaluate | report | all
STV_BEATS_colab.ipynb      GPU training on Google Colab
stvbeats/
  config.py                hyper-parameters (default 20,000 / quick / paper)
  data.py                  step 0: data loading and EDA
  preprocessing.py         steps 1-4: cleaning → tokenization → normalization
  representations.py       step 5: one-hot, BoW, TF-IDF, Word2Vec
  skip_thought.py          skip-thought uni/bi/combine + CBOW expansion
  autoencoder.py           LSTM autoencoder
  extractive.py            SentRev, SentNov, FinalScore
  skipflow.py              ★ our contribution
  abstractive.py           bi-encoder GRU + attention + beam search + provenance
  evaluation.py            ROUGE
  pipeline.py              orchestration, checkpoints, saving
  report.py                visual HTML report
tests/                     worked examples from the course (11 tests)
kaggle/                    Kaggle training notebooks and guide (v2, v3)
data/                      small sample of offline articles
outputs/                   report.html, metrics.json, logs/
stv_beats_v2_resultats/    v2 metrics, logs, tuning
stv_beats_v3_resultats/    v3 (final) metrics, logs, tuning
docs/                      project report (PDF), presentation, figures, LaTeX sources
```
"""Rapport visuel pas-à-pas (HTML autonome) : du choix des données jusqu'à ROUGE."""
from __future__ import annotations

import base64
import html
import io
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .data import DATA_CHOICE, corpus_statistics  # noqa: E402
from .evaluation import PAPER_RESULTS  # noqa: E402
from .preprocessing import word_frequencies  # noqa: E402
from .representations import (Word2VecScratch, bag_of_words, context_pairs,  # noqa: E402
                              cosine_matrix, one_hot, tf_idf)

C = {"ink": "#1f2430", "muted": "#6b7280", "a": "#2563eb", "b": "#d97706", "c": "#059669",
     "d": "#dc2626", "grid": "#e5e7eb"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9ca3af", "axes.grid": True, "grid.color": C["grid"],
                     "grid.linewidth": 0.6, "figure.dpi": 110})


def fig_html(fig, w="100%") -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return f'<img style="width:{w};max-width:100%" src="data:image/png;base64,' \
           f'{base64.b64encode(buf.getvalue()).decode()}"/>'


def esc(x) -> str:
    return html.escape(str(x))


def table(headers, rows, cls="") -> str:
    h = "".join(f"<th>{esc(x)}</th>" for x in headers)
    b = "".join("<tr>" + "".join(f"<td>{c if isinstance(c, Raw) else esc(c)}</td>" for c in r)
                + "</tr>" for r in rows)
    return f'<div class="tw"><table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


class Raw(str):
    pass


def chips(tokens, color=None) -> Raw:
    return Raw("".join(f'<span class="chip"{f" style=background:{color}" if color else ""}>'
                       f"{esc(t)}</span>" for t in tokens))


def heat(ax, m, xl=None, yl=None, cmap="Blues", fmt=None):
    ax.imshow(m, cmap=cmap, aspect="auto")
    ax.grid(False)
    if xl is not None:
        ax.set_xticks(range(len(xl)), xl, rotation=60, ha="right", fontsize=7)
    if yl is not None:
        ax.set_yticks(range(len(yl)), yl, fontsize=7)
    if fmt and m.size <= 400:
        for (i, j), v in np.ndenumerate(m):
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6,
                    color="white" if v > m.max() * 0.6 else C["ink"])


SEC = []


def section(num, title, intro, body, course=None, paper=None):
    tags = ""
    if course:
        tags += f'<span class="tag t-course">Cours · {esc(course)}</span>'
    if paper:
        tags += f'<span class="tag t-paper">Article · {esc(paper)}</span>'
    SEC.append((num, title))
    return (f'<section id="s{num}"><div class="sh"><span class="num">{num}</span><h2>{esc(title)}</h2>'
            f'</div><div class="tags">{tags}</div><p class="intro">{intro}</p>{body}</section>')


# =================================================================================
def build_report(model, train_raw, test_raw, demo: int = 0, log=print):
    html_page = render_report(model, train_raw, test_raw[demo % len(test_raw)], f"test #{demo}", log)
    out = model.cfg.out_dir / "report.html"
    out.write_text(html_page, encoding="utf-8")
    return out


def render_report(model, train_raw, d: dict, label: str = "", log=print) -> str:
    cfg = model.cfg
    demo = label
    SEC.clear()
    log("[rapport] analyse de l'article de démonstration …")
    r = model.analyze(d, trace=True)
    doc = r["doc"]
    tr = doc.trace
    n = len(doc.sentences)
    parts = []

    # ----------------------------------------------------------- 0. pipeline
    flow = ["Données<br><small>CNN/DM</small>", "Pré-traitement<br><small>Chap. 2</small>",
            "Représentations<br><small>Chap. 3</small>", "Skip-thought<br><small>4800→1024 d</small>",
            "Autoencodeur<br><small>LSTM</small>", "Scores<br><small>Rev · Nov</small>",
            "★ SkipFlow<br><small>cohérence</small>", "Bi-encodeur<br><small>GRU + attention</small>",
            "ROUGE<br><small>évaluation</small>"]
    boxes = "".join(f'<a class="node{" star" if "★" in f else ""}" href="#s{i}">{f}</a>'
                    + ('<span class="arr">→</span>' if i < len(flow) - 1 else "")
                    for i, f in enumerate(flow))
    parts.append(f'<div class="flow">{boxes}</div>')

    # ----------------------------------------------------------- 1. données
    stats = corpus_statistics(train_raw[:1000])
    fig, axs = plt.subplots(1, 2, figsize=(9, 2.6))
    axs[0].hist(stats["_article_words"], bins=40, color=C["a"])
    axs[0].set_title("Longueur des articles (mots)")
    axs[1].hist(stats["_summary_words"], bins=30, color=C["b"])
    axs[1].set_title("Longueur des highlights (mots)")
    rows = [(k, ", ".join(v) if isinstance(v, list) else v) for k, v in DATA_CHOICE.items()]
    srows = [(k, f"{v:.2f}" if isinstance(v, float) else v) for k, v in stats.items()
             if not k.startswith("_")]
    body = table(["critère", "choix"], rows) + '<div class="two">' + table(["statistique (1000 articles)", "valeur"], srows) \
        + fig_html(fig) + "</div>" \
        + f'<h3>Article de démonstration ({demo})</h3><div class="quote">{esc(d["article"][:1500])}…</div>' \
        + f'<h3>Résumé de référence (highlights)</h3><div class="quote ref">{esc(d["summary"])}</div>'
    parts.append(section(1, "Choix des données", "Le résumé automatique est une tâche du Chapitre 1 "
                         "(texte → résumé extractif ou abstractif). On a besoin de paires (article, "
                         "résumé humain) en grand nombre pour apprendre, et d'un gold standard pour ROUGE.",
                         body, "Chap. 1 — types de données, tâches", "§5.1, Table 1"))

    # ----------------------------------------------------------- 2. nettoyage
    rows = []
    prev = None
    for name, txt in tr["cleaning"]:
        changed = "—" if prev is None else ("modifié" if txt != prev else "inchangé")
        rows.append((name, changed, len(txt), txt[:220] + ("…" if len(txt) > 220 else "")))
        prev = txt
    body = table(["étape", "effet", "caractères", "extrait"], rows)
    parts.append(section(2, "Nettoyage du texte brut", "Suppression de tout ce qui ne porte pas de "
                         "sens : balises, URL, en-têtes d'agence, emojis convertis en texte, "
                         "contractions développées (<code>can't → cannot</code>), espaces multiples "
                         "(<code>\" \".join(text.split())</code>).", body,
                         "Chap. 2 — Normalization", "§4.1 « unnecessary data and tags are removed »"))

    # ----------------------------------------------------------- 3. segmentation + tokenisation
    seg = tr["segmenters"]
    srows = [(k, len(v), " ‖ ".join(x[:70] for x in v[:3])) for k, v in seg.items()]
    trows = [(k, len(v), chips(v[:30])) for k, v in tr["tokenizers"].items()]
    body = "<h3>Segmentation en phrases (sentence tokenization)</h3>" + \
        table(["méthode", "nb phrases (1200 premiers car.)", "3 premières"], srows) + \
        f'<h3>Tokenisation en mots de la phrase 1</h3><div class="quote">{esc(doc.sentences[0].text)}</div>' + \
        table(["tokenizer", "nb tokens", "tokens"], trows) + \
        '<p class="note">Choix retenu : <b>nltk.sent_tokenize</b> (Punkt gère « U.S. », « Mr. ») et ' \
        '<b>nltk.word_tokenize</b> (style Penn Treebank : ponctuation séparée, contractions découpées). ' \
        '<code>str.split()</code> laisse la ponctuation collée (« world! »).</p>'
    parts.append(section(3, "Segmentation et tokenisation", "Le texte nettoyé est découpé en phrases "
                         "(unités de base de skip-thought) puis chaque phrase en tokens.", body,
                         "Chap. 2 — Tokenization (split, NLTK, spaCy…)", "§4.1 segmentation, tokenization"))

    # ----------------------------------------------------------- 4. normalisation
    nrows = [(k, len(v), chips(v[:28])) for k, v in tr["normalization"]]
    lrows = tr["stem_vs_lemma"]
    st = tr["stats"]
    body = table(["étape", "nb", "tokens de la phrase 1"], nrows) + '<div class="two">' + \
        table(["mot", "PorterStemmer", "lemme spaCy"], lrows) + \
        table(["mesure", "valeur"], list(st.items())) + "</div>" + \
        '<p class="note"><b>Deux vues</b> sont conservées : la vue « article » (stopwords supprimés + ' \
        'stems) alimente One-hot/BoW/TF-IDF ; la vue « réseau » (minuscules, sans ponctuation, ' \
        'stopwords gardés) alimente les GRU, car un décodeur doit régénérer une phrase grammaticale ' \
        '(supprimer « not » inverse le sens). Les phrases de moins de 5 mots sont supprimées (§4.1).</p>'
    if doc.dropped:
        body += "<h3>Phrases supprimées (&lt; 5 mots)</h3>" + chips(doc.dropped[:10])
    parts.append(section(4, "Normalisation, stopwords, stemming vs lemmatisation",
                         "Lowercasing, suppression de la ponctuation (<code>string.punctuation</code>) et "
                         "des stopwords NLTK, puis réduction à la racine. Le stemming tronque "
                         "(« studies → studi »), la lemmatisation renvoie un mot du dictionnaire.", body,
                         "Chap. 2 — Lowercasing, Stopwords, Stemming, Lemmatization",
                         "§4.1 stop word removal, stemming"))

    # ----------------------------------------------------------- 5. analyse linguistique
    prow = [(a, b, c, dd, e) for a, b, c, dd, e in tr["pos"]]
    ents = {}
    for t, lab in tr["entities"]:
        ents.setdefault(lab, [])
        if t not in ents[lab]:
            ents[lab].append(t)
    erows = [(k, chips(v[:12])) for k, v in sorted(ents.items(), key=lambda x: -len(x[1]))]
    try:
        from wordcloud import WordCloud
        wc = WordCloud(width=900, height=330, background_color="white", colormap="viridis") \
            .generate_from_frequencies(word_frequencies(doc))
        fig, ax = plt.subplots(figsize=(9, 3.3))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        wch = fig_html(fig)
    except Exception:
        wch = ""
    body = table(["token", "POS", "tag", "dépendance", "head"], prow, "small") + \
        '<h3>Arbre de dépendances (spaCy displacy)</h3>' + \
        f'<div class="svgbox">{tr.get("dep_svg", "")}</div>' + \
        "<h3>Entités nommées</h3>" + table(["type", "entités"], erows) + \
        "<h3>Word Cloud (tokens normalisés)</h3>" + wch
    parts.append(section(5, "POS tagging, dépendances, entités, word cloud",
                         "Analyse linguistique de visualisation : elle n'entre pas dans le score de "
                         "l'article, mais elle aide à comprendre ce que les tokens représentent.", body,
                         "Chap. 2 — POS, analyse en dépendances, Word Cloud"))

    # ----------------------------------------------------------- 6. représentations classiques
    k = min(5, n)
    docs5 = [s.paper_tokens for s in doc.sentences[:k]]
    vocab, tf, idf, tfidf = tf_idf(docs5)
    vl = list(vocab)
    _, oh = one_hot(docs5[:1], vocab)
    show = min(len(vl), 30)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    heat(axs[0], oh[0][:, :show], vl[:show], docs5[0], "Greys")
    axs[0].set_title("One-hot — phrase 1 (mots × |V|)")
    heat(axs[1], tf[:, :show], vl[:show], [f"S{i + 1}" for i in range(k)], "Blues", "{:d}")
    axs[1].set_title("Bag of words (comptes)")
    heat(axs[2], tfidf[:, :show], vl[:show], [f"S{i + 1}" for i in range(k)], "Oranges", "{:.1f}")
    axs[2].set_title("TF-IDF = TF × [ln((1+N)/(1+DF))+1]")
    rep1 = fig_html(fig)
    # vérification sur l'exemple du cours
    cd = [["NLP", "analyzes", "text"], ["ML", "improves", "NLP", "NLP"],
          ["Text", "data", "needs", "preprocessing"]]
    cv, _, cidf, ctf = tf_idf(cd)
    crow = [(w, f"{cidf[i]:.3f}") + tuple(f"{ctf[j, i]:.3f}" for j in range(3)) for w, i in cv.items()]
    # Word2Vec from scratch sur le corpus du cours
    corpus = [["text", "data", "needs", "preprocessing", "operations"],
              ["nlp", "analyzes", "text", "data"], ["ml", "improves", "nlp"]]
    w_cb = Word2VecScratch(corpus, dim=8, window=2, mode="cbow").train(150)
    w_sg = Word2VecScratch(corpus, dim=8, window=2, mode="skipgram").train(150)
    fig, ax = plt.subplots(figsize=(4.5, 2.4))
    ax.plot(w_cb.losses, color=C["a"], label="CBOW")
    ax.plot(w_sg.losses, color=C["b"], label="Skip-gram")
    ax.set_title("Word2Vec from scratch — perte CE")
    ax.set_xlabel("époque")
    ax.legend(frameon=False)
    w2vfig = fig_html(fig)
    pc = context_pairs(corpus[0], 2, "cbow")
    ps = context_pairs(corpus[0], 2, "skipgram")
    prow = [(" ".join(a), b, b2, " ".join(c2)) for (a, b), (b2, c2) in zip(pc, ps)]
    # gensim CBOW voisins
    kv = model.w2v.wv
    probe = [w for w in ["police", "president", "money", "school", "football", "said", "children"]
             if w in kv][:6]
    nrow = [(w, ", ".join(f"{x} ({s:.2f})" for x, s in kv.most_similar(w, topn=6))) for w in probe]
    simtf = cosine_matrix(tfidf)
    body = rep1 + "<h3>Vérification de la formule sur l'exemple du cours</h3>" + \
        table(["mot", "IDF", "TF-IDF d1", "TF-IDF d2", "TF-IDF d3"], crow, "small") + \
        '<p class="note">Résultats identiques aux diapositives : IDF(nlp)=1.287, IDF(analyzes)=1.693, ' \
        'TF-IDF(nlp, d2)=2.574.</p>' + \
        '<h3>Word2Vec : paires d\'entraînement (fenêtre = 2)</h3>' + \
        table(["CBOW : contexte", "→ cible", "Skip-gram : cible", "→ contexte"], prow, "small") + \
        f'<div class="two">{w2vfig}<div>' + \
        table(["mot", "voisins CBOW (corpus CNN/DM, cosinus)"], nrow, "small") + "</div></div>" + \
        f'<p class="note">Limite (cours) : BoW/TF-IDF sont creux et de grande dimension (|V| = ' \
        f'{len(vl)} rien que pour 5 phrases) et ignorent l\'ordre et la sémantique. Similarité TF-IDF ' \
        f'moyenne entre phrases : {simtf[~np.eye(k, dtype=bool)].mean():.3f}. → besoin d\'embeddings ' \
        f'denses, puis d\'embeddings de <b>phrases</b>.</p>'
    parts.append(section(6, "Représentations vectorielles classiques",
                         "Les trois premières représentations du cours appliquées aux 5 premières phrases "
                         "(vue « article »), puis Word2Vec CBOW / Skip-gram implémentés étape par étape "
                         "(one-hot → paires → forward → softmax → cross-entropy → backprop → W1[i]).",
                         body, "Chap. 3 — One-hot, BoW, TF-IDF, Word2Vec, cosinus"))

    # ----------------------------------------------------------- 7. skip-thought
    h = model.history
    fig, axs = plt.subplots(1, 2, figsize=(10, 2.8))
    for key, col in (("uni_skip", C["a"]), ("bi_skip", C["b"])):
        if h.get(key):
            x, y = zip(*h[key])
            axs[0].plot(x, y, color=col, label=key.replace("_", "-"))
    axs[0].set_title("Skip-thought : CE(prev) + CE(next)")
    axs[0].set_xlabel("pas")
    axs[0].legend(frameon=False)
    V = r["vecs"]
    Vc = V - V.mean(0)
    U, S_, Wt = np.linalg.svd(Vc, full_matrices=False)
    P = Vc @ Wt[:2].T
    selp, self_ = set(r["paper"].selected), set(r["flow"].selected)
    for i, (x, y) in enumerate(P):
        col = C["c"] if i in selp and i in self_ else C["a"] if i in selp else C["b"] if i in self_ else "#cbd5e1"
        axs[1].scatter(x, y, color=col, s=40, zorder=3)
        axs[1].annotate(str(i), (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    axs[1].plot(P[:, 0], P[:, 1], color="#e2e8f0", lw=0.8, zorder=1)
    axs[1].set_title("Phrases du document (ACP des combine-skip)")
    stvfig = fig_html(fig)
    oov0, oov1 = model.encoder.oov_rate([s.model_tokens for s in doc.sentences])
    body = f"""<div class="arch">
      <div><b>s<sub>i-1</sub></b> ← décodeur GRU « prev »</div>
      <div class="mid"><b>s<sub>i</sub></b> → encodeur GRU → <b>h<sub>i</sub></b> (vecteur de pensée)</div>
      <div><b>s<sub>i+1</sub></b> ← décodeur GRU « next »</div></div>""" + \
        table(["", "article", "ce projet (profil laptop)"], [
            ("uni-skip", "2400", str(cfg.stv_uni_dim)), ("bi-skip", "2 × 1200", f"2 × {cfg.stv_bi_dim}"),
            ("combine-skip", "4800", str(model.encoder.dim)), ("embedding mots", "620", str(cfg.stv_emb_dim)),
            ("vocabulaire", "20 000 → 930 911 (expansion)", f"{len(model.vocab)} → {len(model.encoder.ext_itos)}"),
            ("taux OOV du document", "—", f"{100 * oov0:.1f} % → {100 * oov1:.1f} % après expansion CBOW"),
            ("init / optim / clip / batch", "orthogonale, U[-0.1,0.1], Adam, 10, 128", "identique")]) + \
        stvfig + '<p class="note">Couleurs : <span style="color:#2563eb">■</span> choisie par l\'article, ' \
        '<span style="color:#d97706">■</span> par SkipFlow, <span style="color:#059669">■</span> par les deux.</p>'
    parts.append(section(7, "Skip-thought vectors : de l'embedding de mots à l'embedding de phrases",
                         "Skip-gram prédit les <i>mots</i> voisins d'un mot ; skip-thought prédit les "
                         "<i>phrases</i> voisines d'une phrase. L'état final de l'encodeur devient la "
                         "représentation dense de la phrase.", body, "Chap. 3 — Skip-gram → généralisation",
                         "§4.2.1, Fig. 2"))

    # ----------------------------------------------------------- 8. autoencodeur
    fig, axs = plt.subplots(1, 3, figsize=(11, 2.8), gridspec_kw={"width_ratios": [1, 1.4, 1]})
    axs[0].plot(h.get("autoencoder", []), color=C["a"])
    axs[0].set_title("Autoencodeur LSTM — MSE")
    axs[0].set_xlabel("époque")
    heat(axs[1], r["Zi"].T[:40], None, None, "RdBu_r")
    axs[1].set_title("Bottleneck z_i de chaque phrase (40 1ères dims)")
    axs[1].set_xlabel("phrase")
    axs[2].bar(range(n), r["paper"].rev_raw, color=C["a"])
    axs[2].set_title("1 − cos(D, D'_i)  (brut)")
    axs[2].set_xlabel("phrase retirée")
    body = fig_html(fig) + f'<p class="note">D ∈ R<sup>{cfg.ae_bottleneck}</sup> encode le document ' \
        f'entier ; D\'<sub>i</sub> le document privé de la phrase i. Plus le retrait d\'une phrase ' \
        f'déplace D, plus elle est pertinente (Eq. 3).</p>'
    parts.append(section(8, "Autoencodeur profond LSTM (réduction de dimension)",
                         f"La séquence des {model.encoder.dim}-d skip-thought vectors du document passe "
                         f"dans un LSTM encodeur → bottleneck z = r(Wx+s) → LSTM décodeur qui reconstruit "
                         f"la séquence (Eq. 1-2).", body, None, "§4.2.2, Eq. 1-2"))

    # ----------------------------------------------------------- 9. scoring
    p, f = r["paper"], r["flow"]
    off = p.sim[~np.eye(n, dtype=bool)]
    fig, axs = plt.subplots(1, 2, figsize=(10, 2.8))
    axs[0].hist(off, bins=30, color="#94a3b8")
    axs[0].axvline(1.0, color=C["d"], lw=2, label="δ = 1 (article)")
    axs[0].axvline(f.delta, color=C["c"], lw=2, ls="--", label=f"δ* = {f.delta:.3f} (SkipFlow)")
    axs[0].set_title("Distribution des Sim(S_i, S_j)")
    axs[0].legend(frameon=False, fontsize=7)
    x = np.arange(n)
    axs[1].bar(x - 0.2, p.rev, 0.4, color=C["a"], label="SentRev")
    axs[1].bar(x + 0.2, f.nov, 0.4, color=C["c"], label="SentNov (δ*)")
    axs[1].plot(x, p.nov, "o", color=C["d"], ms=3, label="SentNov (δ=1)")
    axs[1].set_title("Scores par phrase")
    axs[1].set_xlabel("phrase")
    axs[1].legend(frameon=False, fontsize=7, ncol=3)
    rows = [(i, s.text[:90] + ("…" if len(s.text) > 90 else ""), f"{p.rev[i]:.2f}", f"{p.nov[i]:.2f}",
             f"{f.nov[i]:.2f}", f.nov_case[i], f"{p.score[i]:.2f}",
             Raw("<b>✓</b>" if i in p.selected else "")) for i, s in enumerate(doc.sentences)]
    body = fig_html(fig) + table(["#", "phrase", "Rev", "Nov δ=1", "Nov δ*", "cas (δ*)",
                                  "Final (article)", "sél."], rows, "small") + \
        f'<p class="warn"><b>Observation critique :</b> avec δ = 1, toute similarité cosinus est &lt; δ, ' \
        f'donc SentNov = 1 pour {100 * np.mean(p.nov == 1):.0f} % des phrases : le terme β·SentNov devient ' \
        f'une constante et ne pénalise plus aucune redondance. Le seuil auto-calibré δ* = μ + σ ' \
        f'= {f.delta:.3f} rend la nouveauté effective ({100 * np.mean(f.nov < 1):.0f} % des phrases pénalisées).</p>'
    parts.append(section(9, "Scores de pertinence et de nouveauté, sélection extractive",
                         "SentRev(D,S<sub>i</sub>) = 1 − cos(D, D'<sub>i</sub>) ; SentNov selon Eq. 4 ; "
                         f"FinalScore = α·Rev + β·Nov avec α = {cfg.alpha}, β = {cfg.beta}. On garde les "
                         "meilleures phrases jusqu'à ≈ 1/3 des mots (résumé intermédiaire).", body,
                         "Chap. 3 — similarité cosinus", "§4.2.2, Eq. 3-5"))

    # ----------------------------------------------------------- 10. SkipFlow
    T = r["T"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.2, 1]})
    lim = np.abs(T).max() or 1
    axs[0].imshow(T, cmap="PuOr", vmin=-lim, vmax=lim)
    axs[0].grid(False)
    axs[0].set_title("T̃[i,j] : s_i prédit spécifiquement s_j ?")
    axs[0].set_xlabel("j (phrase suivante)")
    axs[0].set_ylabel("i")
    axs[1].bar(range(n), f.extra["centrality"], color=C["b"])
    axs[1].set_title("Centralité narrative (flux entrant + sortant)")
    axs[1].set_xlabel("phrase")
    tr_rows = [(k + 1, t["pick"], f"{t['flow']:.2f}", f"{t['score']:.2f}",
                doc.sentences[t["pick"]].text[:80]) for k, t in enumerate(f.extra["flow_trace"])]

    def mark(sel, col):
        return Raw(" ".join(f'<span class="hl" style="background:{col}">{esc(s.text)}</span>'
                            if i in sel else f'<span class="dim">{esc(s.text)}</span>'
                            for i, s in enumerate(doc.sentences)))
    body = """<div class="value"><h3>★ Valeur ajoutée : SkipFlow</h3><ol>
      <li><b>Recycler les décodeurs.</b> L'article entraîne deux décodeurs (phrase précédente / suivante)
      puis les jette. Ils ont pourtant appris P(s<sub>j</sub> | s<sub>i</sub>) : un modèle de discours
      gratuit, sans aucune donnée supplémentaire.</li>
      <li><b>Matrice de transition PMI.</b> T[i,j] = ½[log P<sub>next</sub>(s<sub>j</sub>|h<sub>i</sub>) +
      log P<sub>prev</sub>(s<sub>i</sub>|h<sub>j</sub>)], puis on soustrait la moyenne de la colonne
      pour retirer la « banalité » de s<sub>j</sub>.</li>
      <li><b>Sélection Flow-MMR.</b> score = (1−γ)(α·Rev + β·Nov*) + γ·Flow(c | déjà choisies) : on
      préfère les phrases qui s'enchaînent avec celles déjà retenues → corrige le manque de cohésion
      que l'article reconnaît (§1).</li>
      <li><b>δ* auto-calibré</b> (section 9) et <b>provenance / fidélité</b> du résumé abstractif
      (section 11).</li></ol></div>""" + fig_html(fig) + \
        "<h3>Trace de la sélection gloutonne</h3>" + table(["ordre", "phrase", "Flow", "score", "texte"], tr_rows, "small") + \
        "<h3>Article (δ = 1)</h3>" + f'<div class="doc">{mark(set(p.selected), "#dbeafe")}</div>' + \
        "<h3>SkipFlow</h3>" + f'<div class="doc">{mark(set(f.selected), "#fde68a")}</div>'
    parts.append(section(10, "★ SkipFlow : cohérence narrative par les décodeurs skip-thought",
                         "Aucun ré-entraînement : on réutilise les poids déjà appris.", body))

    # ----------------------------------------------------------- 11. abstractif
    a = r["abs_flow"]
    ap = r["abs_paper"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.2), gridspec_kw={"width_ratios": [1, 2]})
    axs[0].plot(h.get("abstractive", []), color=C["a"], marker="o", ms=3)
    axs[0].set_title("Bi-encodeur — cross-entropy")
    axs[0].set_xlabel("époque")
    att = a["attention"]
    if len(att):
        L = min(len(a["src_tokens"]), att.shape[1], 60)
        heat(axs[1], att[:len(a["tokens"]), :L], a["src_tokens"][:L], a["tokens"], "Greens")
        axs[1].set_title("Attention a_ij (mots générés × mots source)")
    absfig = fig_html(fig)
    palette = ["#dbeafe", "#fde68a", "#bbf7d0", "#fbcfe8", "#ddd6fe", "#fed7aa", "#cffafe", "#e5e7eb"]
    sids = sorted(set(a["provenance"]))
    cmap = {s: palette[k % len(palette)] for k, s in enumerate(sids)}
    gen = " ".join(f'<span class="tok" title="phrase source {pv}" style="background:{cmap.get(pv, "#eee")};'
                   f'{"" if ok else "outline:2px solid #dc2626"}">{esc(w)}</span>'
                   for w, pv, ok in zip(a["tokens"], a["provenance"], a["supported"]))
    legend = " ".join(f'<span class="tok" style="background:{cmap[s]}">S{s}</span>' for s in sids)
    mu = a["importance_mu"]
    fig, ax = plt.subplots(figsize=(11, 1.8))
    L = min(len(mu), len(a["src_tokens"]), 80)
    ax.bar(range(L), mu[:L], color=C["c"])
    ax.set_xticks(range(L), a["src_tokens"][:L], rotation=90, fontsize=6)
    ax.set_title("Encodeur secondaire : poids d'importance µ_t de chaque mot source (Eq. 9)")
    mufig = fig_html(fig)
    inter = " ".join(doc.sentences[i].text for i in f.selected)
    body = '<div class="two"><div><h3>Entrée : résumé intermédiaire (SkipFlow)</h3>' \
        f'<div class="quote">{esc(inter)}</div></div><div><h3>Sortie : résumé abstractif</h3>' \
        f'<div class="quote gen">{gen}</div><p class="note">Couleur = phrase source dominante dans ' \
        f'l\'attention : {legend}. Contour rouge = mot de contenu absent de l\'article (hallucination ' \
        f'potentielle). <b>Fidélité = {100 * a["faithfulness"]:.0f} %</b>.</p>' \
        f'<h3>Même modèle, entrée de l\'article (δ = 1)</h3><div class="quote">{esc(ap["text"])}</div>' \
        f'<h3>Référence</h3><div class="quote ref">{esc(d["summary"])}</div></div></div>' + absfig + mufig
    parts.append(section(11, "Résumé abstractif : bi-encodeur GRU + décodeur à attention",
                         "Encodeur primaire Bi-GRU (contexte + attention), encodeur secondaire GRU qui "
                         "pondère chaque mot (saillance, contexte, redondance avec ce qui est déjà décodé) "
                         f"et ré-encode tous les t = {cfg.secondary_every} pas, décodeur GRU, beam search "
                         f"(taille {cfg.beam_size}).", body, "Chap. 3 → modèles deep learning",
                         "§4.3, Fig. 3, Eq. 6-15"))

    # ----------------------------------------------------------- 12. évaluation
    mpath = cfg.out_dir / "metrics.json"
    if mpath.exists():
        m = json.loads(mpath.read_text(encoding="utf-8"))
        rows = [(k, f"{v['rouge-1']:.2f}", f"{v['rouge-2']:.2f}", f"{v['rouge-l']:.2f}")
                for k, v in m["rouge"].items()]
        prow = [(k,) + tuple(f"{x:.2f}" for x in v) for k, v in PAPER_RESULTS.items()]
        names = list(m["rouge"])
        fig, ax = plt.subplots(figsize=(10, 3.2))
        xx = np.arange(len(names))
        for j, (key, col) in enumerate((("rouge-1", C["a"]), ("rouge-2", C["b"]), ("rouge-l", C["c"]))):
            ax.bar(xx + (j - 1) * 0.27, [m["rouge"][nm][key] for nm in names], 0.27, color=col,
                   label=key.upper())
        ax.set_xticks(xx, [nm.replace(" (", "\n(") for nm in names], fontsize=6.5, rotation=20, ha="right")
        ax.legend(frameon=False, ncol=3)
        ax.set_title(f"ROUGE F1 sur {m['n']} articles de test CNN/DM")
        dg = m["diagnostics"]
        drows = [("phrases avec SentNov ≡ 1 (δ = 1, article)", f"{100 * dg['nov_const_paper']:.1f} %"),
                 ("phrases avec SentNov ≡ 1 (δ*, SkipFlow)", f"{100 * dg['nov_const_flow']:.1f} %"),
                 ("δ* moyen", f"{dg['delta_star']:.3f}"),
                 ("cohésion lexicale top-3 (article → SkipFlow)",
                  f"{dg['cohesion_paper']:.3f} → {dg['cohesion_flow']:.3f}"),
                 ("position relative moyenne des phrases top-3 (article → SkipFlow)",
                  f"{dg.get('relpos_paper', 0):.2f} → {dg.get('relpos_flow', 0):.2f}"),
                 ("fidélité abstractive (article → SkipFlow)",
                  f"{100 * dg['faith_paper']:.1f} % → {100 * dg['faith_flow']:.1f} %"),
                 ("longueurs : document / intermédiaire / abstractif / référence",
                  f"{dg['len_doc']:.0f} / {dg['len_inter']:.0f} / {dg['len_abs']:.0f} / {dg['len_ref']:.0f} mots")]
        body = fig_html(fig) + '<div class="two">' + table(["système (ce projet)", "R-1", "R-2", "R-L"], rows) + \
            table(["système (Tableau 2 de l'article)", "R-1", "R-2", "R-L"], prow) + "</div>" + \
            "<h3>Diagnostics</h3>" + table(["mesure", "valeur"], drows) + \
            f'<p class="note">Échelle : {cfg.n_train} articles d\'entraînement et des vecteurs de ' \
            f'{model.encoder.dim} dimensions contre 287 k articles et 4800 dimensions dans l\'article ; ' \
            'les scores absolus ne sont donc pas comparables au Tableau 2 (le bi-encodeur, en particulier, ' \
            'a besoin de beaucoup plus de données pour générer des phrases fluides). La comparaison ' \
            'pertinente est <b>interne</b> : même modèle, même données, avec ou sans SkipFlow.</p>'
    else:
        body = "<p>Lancer <code>python run_pipeline.py evaluate</code> pour remplir cette section.</p>"
    parts.append(section(12, "Évaluation ROUGE", "ROUGE-N compte les n-grammes communs entre résumé "
                         "système et highlights ; ROUGE-L utilise la plus longue sous-séquence commune.",
                         body, "Chap. 2/3 — Évaluation de modèles", "§5, Tables 2-4"))

    nav = "".join(f'<a href="#s{i}">{i}. {esc(t)}</a>' for i, t in SEC)
    return TEMPLATE.replace("{{NAV}}", nav).replace("{{BODY}}", "".join(parts))


TEMPLATE = """<!doctype html><html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>STV-BEATS pas à pas</title>
<style>
:root{--ink:#1f2430;--muted:#6b7280;--line:#e5e7eb;--bg:#f8fafc;--card:#fff;--a:#2563eb;--b:#d97706}
*{box-sizing:border-box}body{margin:0;font:15px/1.55 system-ui,-apple-system,Segoe UI,sans-serif;color:var(--ink);background:var(--bg)}
header{padding:40px 24px 24px;max-width:1180px;margin:auto}header h1{margin:0;font-size:30px;letter-spacing:-.02em}
header p{color:var(--muted);max-width:820px}
nav{position:sticky;top:0;z-index:5;background:rgba(248,250,252,.95);backdrop-filter:blur(6px);border-bottom:1px solid var(--line);
 display:flex;gap:4px;overflow-x:auto;padding:8px 16px}nav a{white-space:nowrap;font-size:12px;color:var(--muted);text-decoration:none;padding:4px 8px;border-radius:6px}
nav a:hover{background:#e2e8f0;color:var(--ink)}
main{max-width:1180px;margin:auto;padding:0 16px 80px}
section{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:22px 24px;margin:18px 0}
.sh{display:flex;align-items:center;gap:12px}.sh h2{margin:0;font-size:20px}
.num{flex:none;width:30px;height:30px;border-radius:50%;background:var(--ink);color:#fff;display:grid;place-items:center;font-weight:600;font-size:13px}
.tags{margin:8px 0 0 42px}.tag{display:inline-block;font-size:11px;padding:2px 8px;border-radius:99px;margin-right:6px}
.t-course{background:#ecfdf5;color:#047857}.t-paper{background:#eff6ff;color:#1d4ed8}
.intro{color:#374151;margin:10px 0 14px}h3{font-size:14px;margin:18px 0 8px}
.tw{overflow-x:auto;margin:8px 0}table{border-collapse:collapse;width:100%;font-size:13px}
th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}th{background:#f1f5f9;font-weight:600}
table.small{font-size:12px}
.chip{display:inline-block;background:#f1f5f9;border:1px solid #e2e8f0;border-radius:5px;padding:0 5px;margin:1px;font:12px ui-monospace,Menlo,monospace}
.quote{background:#f8fafc;border-left:3px solid #94a3b8;padding:10px 14px;font-size:13.5px;border-radius:4px}
.quote.ref{border-color:#059669;background:#f0fdf4}.quote.gen{border-color:var(--b);background:#fffbeb;line-height:2}
.note{font-size:13px;color:#475569;background:#f8fafc;padding:8px 12px;border-radius:6px}
.warn{font-size:13.5px;background:#fef2f2;border:1px solid #fecaca;color:#7f1d1d;padding:10px 14px;border-radius:8px}
.value{background:linear-gradient(135deg,#fffbeb,#fef3c7);border:1px solid #fcd34d;border-radius:10px;padding:6px 18px;margin-bottom:12px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:18px;align-items:start}@media(max-width:820px){.two{grid-template-columns:1fr}}
.flow{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin:6px 0 10px}
.node{background:#fff;border:1px solid #cbd5e1;border-radius:9px;padding:8px 12px;text-align:center;font-size:13px;font-weight:600;color:var(--ink);text-decoration:none}
.node small{font-weight:400;color:var(--muted)}.node.star{background:#fef3c7;border-color:#f59e0b}.arr{color:#94a3b8}
.svgbox{overflow-x:auto;background:#fff;border:1px solid var(--line);border-radius:8px}
.doc{font-size:13px;line-height:1.7}.hl{padding:1px 2px;border-radius:3px}.dim{color:#9ca3af}
.tok{display:inline-block;padding:0 4px;border-radius:4px;margin:1px}
.arch{display:grid;gap:6px;text-align:center;margin:8px 0 14px;font-size:14px}.arch div{padding:8px;border:1px dashed #cbd5e1;border-radius:8px}
.arch .mid{background:#eff6ff;border-style:solid;border-color:#93c5fd}
code{background:#f1f5f9;padding:1px 4px;border-radius:4px;font-size:12.5px}
</style></head><body>
<header><h1>STV-BEATS, étape par étape</h1>
<p>Skip-Thought Vector and Bi-Encoder based Automatic Text Summarizer (Tomer &amp; Kumar, <i>Knowledge-Based
Systems</i> 240, 2022) : le processus NLP complet, du choix des données à l'évaluation, appliqué à un article
réel, avec la valeur ajoutée <b>SkipFlow</b>.</p>
<p><b>Réalisé par :</b> YAAKOUB OULHA · Mohamed KOUSSAIR · Mohamed ZAHAR — Master SDIA, NLP</p></header>
<nav>{{NAV}}</nav><main>{{BODY}}</main></body></html>"""

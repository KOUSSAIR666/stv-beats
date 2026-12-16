"""STV-BEATS : interface de démonstration.   streamlit run app.py

Trois versions de notre modèle (v1, v2, v3) + les chiffres publiés de l'article (Tomer & Kumar, 2022).
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from stvbeats.config import Config
from stvbeats.data import load_samples

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="STV-BEATS · Démo", page_icon="📰", layout="wide",
                   initial_sidebar_state="expanded")

# ---------------------------------------------------------------- versions disponibles
VERSIONS = {
    "v3": dict(label="v3 · 249 337 articles", models=ROOT / "stv_beats_v3_resultats" / "models",
               metrics=ROOT / "stv_beats_v3_resultats" / "outputs" / "metrics.json",
               desc="Échelle de l'article (249 337 articles CNN + Daily Mail, Kaggle 2 × T4). "
                    "Dropout, coverage, longueur des résumés réglée sur la validation. **Version finale.**"),
    "v2": dict(label="v2 · 100 000 articles", models=ROOT / "stv_beats_v2_resultats" / "models",
               metrics=ROOT / "stv_beats_v2_resultats" / "outputs" / "metrics.json",
               desc="CNN + Daily Mail tirés au hasard, mécanisme de copie, vocabulaire 50k, "
                    "SkipFlow réglé sur la validation."),
    "v1": dict(label="v1 · 20 000 articles", models=ROOT / "models",
               metrics=ROOT / "outputs" / "metrics.json",
               desc="Premier modèle (Google Colab, 101 min). Biais : 100 % CNN. "
                    "Conservé comme diagnostic."),
}
AVAILABLE = {k: v for k, v in VERSIONS.items() if (v["models"] / "stv_beats.pt").exists()}

# Chiffres publiés dans l'article (Tableau CNN/DM, ROUGE F1). Le code et les poids ne sont pas publics.
PAPER = {
    "STV-BEATS (article, publié)": (45.53, 23.52, 39.10),
    "HH-ATS (cité par l'article)": (43.16, 20.32, 39.10),
    "SummCoder (cité par l'article)": (41.20, 18.78, 37.96),
    "DEATS (cité par l'article)": (40.85, 18.08, 37.13),
    "PGC (cité par l'article)": (39.53, 17.28, 36.38),
    "ABS (cité par l'article)": (35.46, 13.30, 32.65),
}
SYS = {  # clé metrics.json → libellé court
    "Lead-3": "Lead-3 (baseline)",
    "TF-IDF centroïde (cours)": "TF-IDF (méthode du cours)",
    "STV-BEATS extractif top-3 (δ=1, article)": "Méthode de l'article · extractif",
    "STV-BEATS abstractif (article)": "Méthode de l'article · abstractif",
    "STV-BEATS + SkipFlow extractif top-3": "SkipFlow · extractif",
    "STV-BEATS + SkipFlow sans bonus de position top-3": "SkipFlow sans position · extractif",
    "STV-BEATS + SkipFlow abstractif": "SkipFlow · abstractif",
}

# ---------------------------------------------------------------- style
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Source+Serif+4:wght@600&display=swap');
  html, body, [class*="css"], .stMarkdown { font-family: 'Inter', sans-serif; }
  .block-container { padding-top: 1.6rem; max-width: 1350px; }
  .hero { background: linear-gradient(120deg,#0f1f3d 0%,#1d3a6e 60%,#2c5aa0 100%); color:#fff;
          border-radius: 14px; padding: 26px 30px; margin-bottom: 18px; }
  .hero h1 { font-family:'Source Serif 4',serif; font-size: 2.0rem; margin:0 0 4px; color:#fff; }
  .hero p { margin: 2px 0; opacity: .88; font-size: .95rem; }
  .hero .pill { display:inline-block; background: rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.25);
                padding: 3px 11px; border-radius: 99px; font-size: .78rem; margin: 10px 6px 0 0; }
  .card { border:1px solid #e3e8f0; border-radius: 12px; padding: 16px 18px; background:#fff;
          box-shadow: 0 1px 3px rgba(15,31,61,.05); height: 100%; margin-bottom: 12px; }
  .card h4 { margin: 0 0 6px; font-size: .98rem; color:#0f1f3d; }
  .card .txt { font-size: .92rem; line-height: 1.55; color:#253046; }
  .card.ref { background:#f6f8fb; border-style: dashed; }
  .card.best { border: 2px solid #2c5aa0; }
  .tag { display:inline-block; font-size:.72rem; font-weight:600; padding:2px 8px; border-radius:6px;
         margin-right:6px; vertical-align: middle; }
  .t-ext { background:#e6f0ff; color:#1d3a6e; } .t-abs { background:#fdeee3; color:#8a3b00; }
  .t-base { background:#eef1f4; color:#4a5568; } .t-new { background:#e5f6ec; color:#16653a; }
  .score { float:right; font-weight:700; color:#2c5aa0; font-size:.9rem; }
  .muted { color:#6b7688; font-size:.82rem; }
  .sent { padding:5px 8px; border-radius:6px; margin:3px 0; font-size:.88rem; line-height:1.45; }
  .s-sel-p { background:#e6f0ff; } .s-sel-f { background:#e5f6ec; } .s-both { background:#fff4cc; }
  .unfaith { background:#ffd9d9; border-radius:3px; padding:0 2px; }
  div[data-testid="stMetricValue"] { font-size: 1.55rem; }
  footer { visibility: hidden; }
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- chargement
@st.cache_resource(show_spinner="Chargement du modèle…")
def get_model(version: str):
    from stvbeats.pipeline import STVBeats
    cfg = Config()
    cfg.model_dir = VERSIONS[version]["models"]
    m = STVBeats.load(cfg, VERSIONS[version]["models"])
    m.defaults = dict(alpha=m.cfg.alpha, gamma=m.cfg.gamma, ratio=m.cfg.extract_ratio,
                      beam=m.cfg.beam_size)
    return m


@st.cache_data
def get_data():
    files = sorted((ROOT / "data").glob("cnndm_*.json"))
    if files:
        d = json.loads(files[-1].read_text(encoding="utf-8"))
        return d["train"], d["test"]
    s = load_samples()
    return s, s


@st.cache_data
def get_metrics():
    out = {}
    for k, v in VERSIONS.items():
        if v["metrics"].exists():
            out[k] = json.loads(v["metrics"].read_text(encoding="utf-8"))
    return out


def esc(t: str) -> str:
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def r1(text: str, ref: str):
    if not ref or not ref.strip() or not text.strip():
        return None
    from stvbeats.evaluation import rouge
    s = rouge(text, ref)
    return {k: 100 * v[2] for k, v in s.items()}


def card(title, tag, tagcls, text, ref, extra="", cls=""):
    sc = r1(text, ref)
    score = f'<span class="score">R-1 {sc["rouge-1"]:.1f}</span>' if sc else ""
    return (f'<div class="card {cls}">{score}<h4><span class="tag {tagcls}">{tag}</span>{title}</h4>'
            f'<div class="txt">{text}</div>{extra}</div>'), sc


def abs_html(res: dict) -> str:
    """Texte abstractif, mots absents de l'article surlignés en rouge."""
    v = res
    toks = v.get("tokens") or v["text"].split()
    flags = v.get("supported")
    if not flags or len(flags) != len(toks):
        return esc(v["text"])
    return " ".join(esc(t) if ok else f'<span class="unfaith">{esc(t)}</span>'
                    for t, ok in zip(toks, flags))


def run(model, doc, settings):
    c = model.cfg
    c.alpha, c.gamma = settings["alpha"], settings["gamma"]
    c.beta = 1 - c.alpha
    c.extract_ratio, c.beam_size = settings["ratio"], settings["beam"]
    return model.analyze(doc)


# ---------------------------------------------------------------- en-tête
st.markdown("""
<div class="hero">
  <h1>STV-BEATS : résumé automatique de textes</h1>
  <p>Skip-thought vectors → autoencodeur LSTM → résumé extractif → bi-encodeur GRU abstractif
     (Tomer &amp; Kumar, <i>Knowledge-Based Systems</i>, 2022) · contribution : <b>SkipFlow</b></p>
  <p>YAAKOUB OULHA · Mohamed KOUSSAIR · Mohamed ZAHAR · Master SDIA, NLP</p>
  <span class="pill">3 versions entraînées</span><span class="pill">CNN / Daily Mail</span>
  <span class="pill">ROUGE officiel (Google)</span>
</div>""", unsafe_allow_html=True)

if not AVAILABLE:
    st.error("Aucun modèle trouvé (dossiers `models/`, `stv_beats_v2_resultats/`, `stv_beats_v3_resultats/`).")
    st.stop()

train, test = get_data()
samples = load_samples()
metrics = get_metrics()

# ---------------------------------------------------------------- barre latérale
with st.sidebar:
    st.markdown("### Modèle")
    version = st.radio("Version", list(AVAILABLE), format_func=lambda k: AVAILABLE[k]["label"],
                       label_visibility="collapsed")
    st.caption(AVAILABLE[version]["desc"].replace("**", ""))
    st.markdown("### Texte")
    src = st.radio("Source", ["Exemple", "Article de test CNN/DM", "Coller un texte"],
                   label_visibility="collapsed")
    if src == "Article de test CNN/DM":
        i = st.number_input("Index de l'article", 0, len(test) - 1, 0)
        doc = test[i]
    elif src == "Exemple":
        j = st.selectbox("Exemple", range(len(samples)), format_func=lambda k: f"Exemple {k + 1}")
        doc = samples[j]
    else:
        doc = {"article": st.text_area("Article (en anglais)", height=220,
                                       placeholder="Collez un article de presse en anglais…"),
               "summary": st.text_area("Résumé de référence (optionnel)", height=80)}
    model = get_model(version)
    dft = model.defaults
    with st.expander("Réglages avancés"):
        settings = dict(
            alpha=st.slider("α : pertinence (β = 1 − α)", 0.0, 1.0, float(dft["alpha"]), 0.05),
            gamma=st.slider("γ : cohérence SkipFlow", 0.0, 1.0, float(dft["gamma"]), 0.05),
            ratio=st.slider("Taille du résumé intermédiaire", 0.15, 0.6, float(dft["ratio"]), 0.01),
            beam=st.select_slider("Largeur du beam", [1, 2, 4, 6], int(dft["beam"])),
        )
        st.caption("Valeurs par défaut : celles réglées sur la validation pour cette version.")
    go = st.button("Résumer", type="primary", use_container_width=True)
    st.markdown("---")
    st.caption("📄 Rapport : `docs/Rapport_STV-BEATS.pdf`  \n🎤 Présentation : `docs/presentation/index.html`")

ref = (doc.get("summary") or "").strip()
tab_sum, tab_cmp, tab_res, tab_pipe, tab_about = st.tabs(
    ["Résumer", "Comparer les versions", "Résultats", "Pipeline pas à pas", "À propos"])

# ================================================================ 1. résumer
with tab_sum:
    if go:
        st.session_state["last"] = (version, doc, settings)
    last = st.session_state.get("last")
    if not last or not last[1]["article"].strip():
        st.info("Choisissez une version et un texte dans la barre latérale, puis cliquez sur **Résumer**.")
    else:
        v, d, s = last
        ref = (d.get("summary") or "").strip()
        with st.spinner(f"{AVAILABLE[v]['label']} : pré-traitement → skip-thought → autoencodeur → "
                        "scores → SkipFlow → bi-encodeur…"):
            res = run(get_model(v), d, s)
        if "paper" not in res:
            st.warning("Texte trop court : aucune phrase exploitable.")
        else:
            m = get_model(v)
            dc = res["doc"]
            st.markdown(f"**{AVAILABLE[v]['label']}** · {len(dc.sentences)} phrases · "
                        f"{len(d['article'].split())} mots")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### Méthode de l'article")
                h, sp = card("Extractif (3 phrases, δ = 1)", "EXTRACTIF", "t-ext",
                             esc(m.text_of(res, "paper_k3")), ref)
                st.markdown(h, unsafe_allow_html=True)
                h, ap = card("Abstractif (bi-encodeur GRU)", "ABSTRACTIF", "t-abs",
                             abs_html(res["abs_paper"]), ref)
                st.markdown(h, unsafe_allow_html=True)
            with c2:
                st.markdown("#### Notre contribution : SkipFlow")
                h, sf = card("Extractif (3 phrases, cohérence + δ*)", "EXTRACTIF", "t-new",
                             esc(m.text_of(res, "flow_k3")), ref)
                st.markdown(h, unsafe_allow_html=True)
                h, af = card("Abstractif (bi-encodeur GRU)", "ABSTRACTIF", "t-new",
                             abs_html(res["abs_flow"]), ref)
                st.markdown(h, unsafe_allow_html=True)
            b1, b2 = st.columns(2)
            with b1:
                h, lp = card("Lead-3 : les 3 premières phrases", "BASELINE", "t-base",
                             esc(m.text_of(res, "lead3")), ref)
                st.markdown(h, unsafe_allow_html=True)
            with b2:
                if ref:
                    st.markdown(f'<div class="card ref"><h4><span class="tag t-base">RÉFÉRENCE</span>'
                                f'Résumé humain (highlights)</h4><div class="txt">{esc(ref)}</div></div>',
                                unsafe_allow_html=True)
                else:
                    st.markdown('<div class="card ref"><h4>Pas de résumé de référence</h4>'
                                '<div class="muted">Ajoutez-en un pour obtenir les scores ROUGE.</div></div>',
                                unsafe_allow_html=True)
            st.caption("Mots surlignés en rouge dans les résumés abstractifs : absents de l'article "
                       "(contrôle de fidélité SkipFlow). R-1 = ROUGE-1 F1 face au résumé de référence.")

            if ref:
                rows = {n: x for n, x in [("Lead-3", lp), ("Article · extractif", sp),
                                          ("Article · abstractif", ap), ("SkipFlow · extractif", sf),
                                          ("SkipFlow · abstractif", af)] if x}
                df = pd.DataFrame({n: [x["rouge-1"], x["rouge-2"], x["rouge-l"]] for n, x in rows.items()},
                                  index=["ROUGE-1", "ROUGE-2", "ROUGE-L"]).T.round(1)
                with st.expander("Scores ROUGE de cet article"):
                    st.dataframe(df, use_container_width=True)

            with st.expander("Quelles phrases ont été choisies ?"):
                P, F = set(res["paper_k3"].selected), set(res["flow_k3"].selected)
                st.markdown('<span class="tag s-sel-p">article</span><span class="tag s-sel-f">SkipFlow</span>'
                            '<span class="tag s-both">les deux</span>', unsafe_allow_html=True)
                html = ""
                for k, sent in enumerate(dc.sentences):
                    cls = "s-both" if k in P and k in F else "s-sel-p" if k in P else "s-sel-f" if k in F else ""
                    html += f'<div class="sent {cls}"><span class="muted">{k + 1:>2}.</span> {esc(sent.text)}</div>'
                st.markdown(html, unsafe_allow_html=True)

# ================================================================ 2. comparer
with tab_cmp:
    st.markdown("Le même article passe dans **chaque version** du modèle. "
                "On voit l'effet de l'échelle (20k → 100k → 249k articles) et des corrections v2/v3.")
    if st.button("Comparer toutes les versions sur ce texte", disabled=not doc["article"].strip()):
        st.session_state["cmp"] = (doc, settings)
    cmp = st.session_state.get("cmp")
    if cmp:
        d, s = cmp
        ref = (d.get("summary") or "").strip()
        cols = st.columns(len(AVAILABLE))
        for col, v in zip(cols, sorted(AVAILABLE)):
            with col:
                st.markdown(f"#### {AVAILABLE[v]['label']}")
                with st.spinner("Calcul…"):
                    mv = get_model(v)
                    dd = mv.defaults
                    res = run(mv, d, dict(alpha=dd["alpha"], gamma=dd["gamma"], ratio=dd["ratio"],
                                          beam=dd["beam"]))
                if "paper" not in res:
                    st.warning("Texte trop court.")
                    continue
                for title, key, tag, cls in [("Article · abstractif", "abs_paper", "ABSTRACTIF", "t-abs"),
                                             ("SkipFlow · abstractif", "abs_flow", "ABSTRACTIF", "t-new")]:
                    st.markdown(card(title, tag, cls, abs_html(res[key]), ref)[0], unsafe_allow_html=True)
                st.markdown(card("SkipFlow · extractif", "EXTRACTIF", "t-new",
                                 esc(mv.text_of(res, "flow_k3")), ref)[0], unsafe_allow_html=True)
        if ref:
            st.markdown(f'<div class="card ref"><h4><span class="tag t-base">RÉFÉRENCE</span>'
                        f'Résumé humain</h4><div class="txt">{esc(ref)}</div></div>', unsafe_allow_html=True)
        st.caption("Chaque version utilise ses propres réglages par défaut (réglés sur la validation).")

# ================================================================ 3. résultats
with tab_res:
    st.markdown("#### Scores ROUGE sur le jeu de test (F1 %)")
    rows = []
    for name, (a, b, c) in PAPER.items():
        rows.append(dict(Source="Article (publié)", Système=name, **{"ROUGE-1": a, "ROUGE-2": b, "ROUGE-L": c}))
    for v in ("v3", "v2", "v1"):
        mt = metrics.get(v)
        if not mt:
            continue
        off = mt.get("rouge_officiel") or {}
        src_r = off if off else mt["rouge"]
        lkey = "rouge-lsum" if off else "rouge-l"
        for k, lab in SYS.items():
            if k in src_r:
                x = src_r[k]
                rows.append(dict(Source=f"Nous · {v}", Système=lab,
                                 **{"ROUGE-1": x["rouge-1"], "ROUGE-2": x["rouge-2"], "ROUGE-L": x[lkey]}))
    df = pd.DataFrame(rows)

    m3 = metrics.get("v3")
    if m3:
        o = m3["rouge_officiel"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("SkipFlow abstractif (v3)", f'{o["STV-BEATS + SkipFlow abstractif"]["rouge-1"]:.2f}',
                  f'{o["STV-BEATS + SkipFlow abstractif"]["rouge-1"] - o["STV-BEATS abstractif (article)"]["rouge-1"]:+.2f} vs méthode article')
        k2.metric("SkipFlow extractif (v3)", f'{o["STV-BEATS + SkipFlow extractif top-3"]["rouge-1"]:.2f}',
                  f'{o["STV-BEATS + SkipFlow extractif top-3"]["rouge-1"] - o["STV-BEATS extractif top-3 (δ=1, article)"]["rouge-1"]:+.2f} vs méthode article')
        k3.metric("Lead-3 (notre mesure)", f'{o["Lead-3"]["rouge-1"]:.2f}', "littérature : 40,34", delta_color="off")
        k4.metric("Fidélité abstractive", f'{100 * m3["diagnostics"]["faith_flow"]:.1f} %',
                  "mots présents dans la source", delta_color="off")

    c1, c2 = st.columns([3, 2])
    with c1:
        srcs = st.multiselect("Afficher", list(df["Source"].unique()),
                              default=[s for s in df["Source"].unique() if s in ("Article (publié)", "Nous · v3")])
        view = df[df["Source"].isin(srcs)]
        st.dataframe(view, use_container_width=True, hide_index=True, height=420, column_config={
            "ROUGE-1": st.column_config.ProgressColumn("ROUGE-1", format="%.2f", min_value=0, max_value=50),
            "ROUGE-2": st.column_config.NumberColumn(format="%.2f"),
            "ROUGE-L": st.column_config.NumberColumn(format="%.2f")})
    with c2:
        import altair as alt
        evo = df[df["Système"].isin(["Méthode de l'article · abstractif", "SkipFlow · abstractif",
                                     "SkipFlow · extractif", "Lead-3 (baseline)"])
                 & df["Source"].str.startswith("Nous")].copy()
        evo["Version"] = evo["Source"].str.replace("Nous · ", "")
        ch = (alt.Chart(evo).mark_line(point=True, strokeWidth=2.5)
              .encode(x=alt.X("Version:N", sort=["v1", "v2", "v3"]),
                      y=alt.Y("ROUGE-1:Q", scale=alt.Scale(domain=[15, 47])),
                      color=alt.Color("Système:N", legend=alt.Legend(orient="bottom", columns=2)),
                      tooltip=["Système", "Version", alt.Tooltip("ROUGE-1:Q", format=".2f")])
              .properties(height=340, title="Évolution du ROUGE-1, v1 → v3"))
        rule = alt.Chart(pd.DataFrame({"y": [45.53]})).mark_rule(strokeDash=[5, 4], color="#b0413e").encode(y="y")
        txt = alt.Chart(pd.DataFrame({"y": [45.53], "t": ["article : 45,53"]})).mark_text(
            align="left", dx=4, dy=-7, color="#b0413e").encode(y="y", text="t", x=alt.value(0))
        st.altair_chart(ch + rule + txt, use_container_width=True)

    st.markdown("""
<div class="card"><h4>Comment lire ces chiffres</h4><div class="txt">
<b>v1</b> est mesurée sur 300 articles CNN avec notre ROUGE ; <b>v2/v3</b> sur 2 000 articles CNN + Daily Mail avec le
ROUGE officiel de Google (ROUGE-Lsum). Notre Lead-3 (40,43) retrouve la valeur de la littérature (40,34) : la mesure est juste.<br>
Le <b>modèle de l'article n'est pas disponible</b> : ni code ni poids publiés. Nous affichons ses chiffres publiés, et
« Méthode de l'article » désigne notre ré-implémentation fidèle (δ = 1). Notre abstractif v3 se place entre ABS et PGC ;
l'écart aux 45,53 annoncés est discuté dans le rapport (§ Discussion).</div></div>""", unsafe_allow_html=True)

# ================================================================ 4. pipeline
with tab_pipe:
    st.markdown("Rapport visuel complet sur le texte choisi : nettoyage, tokenisation, vecteurs, scores, "
                "matrice de transition SkipFlow, attention du décodeur.")
    if st.button("Générer le rapport pas à pas", disabled=not doc["article"].strip()):
        from stvbeats.report import render_report
        with st.spinner("Génération du rapport (≈ 30 s)…"):
            model.cfg.alpha, model.cfg.gamma = settings["alpha"], settings["gamma"]
            model.cfg.beta = 1 - settings["alpha"]
            st.session_state["page"] = render_report(model, train, doc, src)
    if st.session_state.get("page"):
        components.html(st.session_state["page"], height=1100, scrolling=True)
        st.download_button("Télécharger ce rapport (HTML)", st.session_state["page"],
                           "stv_beats_rapport.html", "text/html")

# ================================================================ 5. à propos
with tab_about:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Les versions")
        for k, v in VERSIONS.items():
            ok = "✅" if k in AVAILABLE else "⛔ non trouvé"
            st.markdown(f"**{v['label']}** {ok}  \n{v['desc']}")
        st.markdown("**Modèle de l'article** ⛔ non publié  \nNi code ni poids disponibles ; "
                    "seuls ses scores publiés sont affichés (onglet Résultats).")
    with c2:
        st.markdown("#### SkipFlow en bref")
        st.markdown("""
- **δ\\* = μ + σ** : seuil de nouveauté calibré par document (avec δ = 1, la nouveauté vaut 1 pour 99,5 % des phrases).
- **Matrice de transition PMI** : les décodeurs skip-thought, jetés par l'article, mesurent l'enchaînement des phrases.
- **Sélection Flow-MMR** : pertinence + nouveauté + cohérence avec les phrases déjà choisies.
- **Contrôle de fidélité** : chaque mot généré absent de l'article est signalé.""")
        st.markdown("#### Documents")
        st.markdown("- Rapport : `docs/Rapport_STV-BEATS.pdf`\n- Présentation : `docs/presentation/index.html`\n"
                    "- Article : `docs/Tomer_Kumar_2022_STV-BEATS.pdf`")

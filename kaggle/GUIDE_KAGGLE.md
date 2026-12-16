# Entraîner STV-BEATS v2 sur Kaggle (2 × T4, 12 h)

## 1. Préparer (une seule fois)
1. Compte Kaggle **vérifié par téléphone** (sinon pas de GPU ni d'Internet).
2. **Create → New Dataset** → glissez `stv_beats_code_v2.zip` → nommez le dataset **`stv-beats-code`** → Create.
3. **Create → New Notebook** → **File → Import Notebook** → `STV_BEATS_kaggle.ipynb`.
4. Panneau de droite :
   - **Session options → Accelerator : GPU T4 × 2**
   - **Session options → Internet : On**
   - **Add Input → Your Work → Datasets → stv-beats-code**

## 2. Lancer pour 12 h sans rester devant
- Cliquez **Save Version** (en haut à droite) → **Save & Run All (Commit)** → **Save**.
- Le notebook tourne **en arrière-plan sur les serveurs de Kaggle** : vous pouvez fermer
  l'onglet et éteindre votre ordinateur. Suivi : **Your Work → Notebooks → (le notebook) → Versions**.
- ⚠️ Ne lancez pas l'entraînement dans la session interactive (bouton ▶) : elle s'arrête si
  vous êtes inactif ou si vous fermez l'onglet.
- Une version « Commit » dure au plus **12 h** ; le quota GPU est de **30 h par semaine**.

## 3. Ce qui se passe pendant ~9 h
| étape | durée estimée |
|---|---|
| téléchargement + mélange CNN/Daily Mail (100 000 / 400 / 2 000 articles) | ~15 min |
| pré-traitement sur 4 cœurs | ~15 min |
| CBOW | ~10 min |
| skip-thought uni (GPU 0) et bi (GPU 1) **en parallèle**, 3 époques, précision mixte | ~2 h 30 |
| autoencodeur + résumés intermédiaires | ~40 min |
| bi-encodeur à copie, 2 GPU, ≤ 20 époques (arrêt anticipé) | ~4–5 h |
| réglage de α, γ et du bonus de position sur la validation | ~10 min |
| évaluation sur 2 000 articles + rapport | ~40 min |

Le code **s'arrête proprement avant 10 h 30** (budget de temps) et sauvegarde un checkpoint
à **chaque époque**. Si Kaggle devait couper plus tôt, rien n'est perdu.

## 4. Si la version s'est arrêtée sur le budget (« INTERROMPU » dans STATUS.txt)
1. Ouvrez le notebook → **Add Input → Your Work → Notebooks** → choisissez **la sortie de la
   version précédente** de ce même notebook.
2. **Save Version → Save & Run All** à nouveau : la cellule 4 recopie les checkpoints et
   l'entraînement **reprend à la dernière époque**.

## 5. Récupérer les résultats
Onglet **Output** de la version → téléchargez `stv_beats_v2_resultats.zip`
(`models/stv_beats.pt`, `models/cbow_vectors.bin`, `outputs/metrics.json`, `outputs/report.html`,
journaux, réglage). Dézippez dans un dossier séparé du projet (ex. `run_v2/`) pour comparer avec
le modèle 20k sans l'écraser.

## Ce qui change dans la v2 (et pourquoi)
| amélioration | problème corrigé |
|---|---|
| échantillon **aléatoire CNN + Daily Mail** | le modèle 20k était entraîné et testé sur **CNN uniquement** (le jeu est ordonné) |
| test **2 000** articles, validation **×2** | mesures plus fiables |
| **mécanisme de copie** (pointer-generator) | noms propres / mots rares inventés, R-2 très bas |
| vocabulaire du bi-encodeur **50 000** mots (comme l'article) | trop de mots inconnus |
| vecteur du document = **moyenne** des états du LSTM | biais de récence (phrase de crédits choisie) |
| suppression des **phrases éditoriales** (« contributed to this report »…) | phrases sans information sélectionnées |
| SkipFlow : **bonus de position** + T normalisée en **ligne et colonne** | style « pyramide inversée » de la presse ; phrases qui « prédisent tout » |
| **α, γ et bonus réglés sur la validation** (126 combinaisons) | paramètres fixés à la main |
| skip-thought **3 époques** au lieu de 2 | vecteurs de phrases sous-entraînés |
| extrait 1/3 **non tronqué** (160 tokens), résumés jusqu'à 80 mots | information perdue |
| validation, meilleur modèle gardé, LR ÷ 2 sur plateau, arrêt anticipé | générateur non convergé |
| **ROUGE officiel** (`rouge-score`, Google) en plus du nôtre | comparabilité |
| 2 GPU, précision mixte, pré-traitement parallèle, reprise | tenir dans 12 h |

---

# v3 : passer à 249 337 articles (l'échelle de l'article)

Notebook : **`STV_BEATS_kaggle_v3.ipynb`**. Il **prolonge** le modèle v2 au lieu de tout recommencer.

## Préparer
1. Dataset du code → **New Version** → nouveau `stv_beats_code_v2.zip` (contient v3).
2. **Create → New Notebook → File → Import Notebook** → `STV_BEATS_kaggle_v3.ipynb`.
3. Session options : **GPU T4 × 2**, **Internet On**.
4. **Add Input** :
   - le dataset du code (vérifiez qu'il pointe sur la **nouvelle version**) ;
   - **Your Work → Notebooks → le notebook v2** (sa sortie contient `stv_beats_v2_resultats.zip`).
5. **Save Version → Save & Run All (Commit)**.

## Ce qui se passe (~7–8 h)
| étape | durée estimée |
|---|---|
| téléchargement + échantillon de 249 337 articles | ~15 min |
| pré-traitement + vecteurs + résumés intermédiaires, par blocs de 5 000 | ~1 h 15 |
| bi-encodeur : départ des poids v2, dropout 0,3, coverage, ≤ 6 époques (~55 min chacune), arrêt anticipé | ~4–5 h 30 |
| réglage α / γ / bonus de position + longueur des résumés (validation) | ~30 min |
| évaluation sur les **mêmes 2 000 articles** de test que v2 + rapport | ~40 min |

Skip-thought et autoencodeur ne sont **pas** ré-entraînés (repris de v2, appris sur 100 000 articles).

## Si « INTERROMPU »
Nouvelle version du même notebook v3 avec **sa propre sortie précédente** en Input (dossier `run3`) :
le bi-encodeur reprend à la dernière époque.

## Résultat
Onglet Output → `stv_beats_v3_resultats.zip`. Nouvelles lignes dans `metrics.json` :
« SkipFlow sans bonus de position » (apport de la cohérence seule) ; `tuning.json` → réglage du décodage.

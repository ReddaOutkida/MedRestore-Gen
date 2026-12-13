# MedRestore Gen — Débruitage de coupes CT par diffusion résiduelle conditionnelle

Projet universitaire (EMSI — Master 1 Intelligence Artificielle, module *IA générative visuelle*, Fiche 04).  
Auteurs : **ETTAOUSSI Nouhaila** et **OUTKIDA Redda** — Encadrante : **Mme Oumayma OUEDRHIRI**.

> **Avertissement clinique :** ce projet est strictement académique. Aucune prétention diagnostique n'est formulée. Une dégradation simulée par bruit de Poisson sur transformée de Radon **n'est pas** équivalente à une véritable acquisition clinique à faible dose.

---

## 1. Données, repli autorisé et partition

N'ayant pas accès à la collection principale *LDCT-and-Projection-Data* dans le délai du projet, nous utilisons le **repli autorisé par la Fiche 04** :
- **Collection :** `LIDC-IDRI` (accès libre via NCI Imaging Data Commons, `idc-index 0.13.5`, DOI `10.7937/K9/TCIA.2015.LO9QL9SX`). Voir [DATA_CARD.md](DATA_CARD.md) pour la fiche de données complète.
- **Sous-ensemble :** 25 patients (1 série CT originale par patient, `instanceCount >= 40`, ordre trié fixe, 4 409 coupes DICOM brutes = 2,32 Go), 30 à 40 coupes utiles par patient (`256×256`, patchs `128×128` en entraînement).
- **Partition stricte par patient (figée avant génération des paires) :** `17 train / 3 val / 5 test` (`seed = 42`, [data/metadata/splits.csv](data/metadata/splits.csv)), protégée par [tests/test_splits.py](tests/test_splits.py). Le jeu de test (`200` coupes propres, `400` paires aux 2 doses) n'a été ouvert qu'à la Phase 3 pour l'évaluation finale.

### Prétraitement et cible « propre »
1. Lecture DICOM (`pydicom`), conversion HU (`pixel_array * RescaleSlope + RescaleIntercept`), tri spatial.
2. Fenêtrage HU fixe `[-1000, 1000]`, normalisation linéaire dans `[0, 1]` (`data_range = 1.0`), rééchantillonnage `256×256`.
3. Simulation faible dose : transformée de Radon (`180` angles, `mu_scale = 0.02`), bruit de **Poisson** sur projections ($I = I_0 e^{-p}$, $N \sim \text{Poisson}(I)$, $\tilde{p} = -\ln(\max(N, 1)/I_0)$) à **deux niveaux de dose** calibrés sur le patient `train` `LIDC-IDRI-0001` :
   - **Dose modérée (`I0 = 3.0e4`) :** PSNR = 33,50 dB, SSIM = 0,7908
   - **Dose basse (`I0 = 5.0e3`) :** PSNR = 26,14 dB, SSIM = 0,4656
   suivie d'une rétroprojection filtrée (`iradon`, filtre rampe).
4. **Référence propre :** FBP du sinogramme **sans bruit** (et non l'image DICOM originale), afin d'isoler l'apprentissage du débruitage des artefacts de discrétisation propres à la FBP.

---

## 2. Formulations mathématiques et architecture partagée

Toutes les méthodes neuronales utilisent le **même `SharedUNet`** ([src/models/unet.py](src/models/unet.py), entraîné **depuis zéro**, `50` époques, `AdamW` `lr=2e-4`, `batch_size=16`, patchs `128×128`, précision mixte AMP, `seed=42`) :

- **Références non génératives :**
  - **NLM (`h_factor = 2.0`)** : filtre *Non-Local Means* réglé sur validation (`PSNR_body` maximisé sur `{0.8..4.0}`).
  - **U-Net $L_1$** : entrée 1 canal ($y$), perte $L_1$ directe.
- **Modèles génératifs par diffusion** (intensités centrées $x_0 = 2x - 1 \in [-1, 1]$, calendrier **cosinus** $s=0{,}008$ sur **$T = 1000$ pas**, EMA `0.995`, échantillonnage **DDIM** $\eta=0$ en $50$ pas justifiés) :
  - **(A) DDPM conditionnel :** $x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1 - \bar{\alpha}_t}\,\varepsilon$, réseau $\varepsilon_\theta([x_t, y], t)$, perte MSE sur $\varepsilon$.
  - **(B) Formulation résiduelle :** diffuse le résidu $r_0 = x_0 - y$ ($r_t = \sqrt{\bar{\alpha}_t}\,r_0 + \sqrt{1 - \bar{\alpha}_t}\,\varepsilon$), perte MSE sur $\varepsilon$, reconstruction $\hat{x}_0 = \text{clip}_{[-1,1]}(y + \hat{r}_0)$.
  - **(C) B + contrainte de contours Sobel :** $\mathcal{L}_C = \mathcal{L}_B + \lambda\,\mathbb{E}\!\left[\bar{\alpha}_t \||\nabla_{\text{Sobel}} \hat{x}_0| - |\nabla_{\text{Sobel}} x_0|\|_1\right]$.

---

## 3. Résultats principaux sur le jeu de test indépendant ($n = 5$ patients)

Évaluation par patient avec **intervalles de confiance à 95 % par bootstrap** ($B = 2\,000$), métriques sur le masque corporel (`data_range = 1.0`) et détecteur de contours **Canny** indépendant de Sobel (calibré uniquement sur validation : `sigma=1.2`, `low=0.10`, `high=0.25`, `d=2` px).

| Dose | Méthode | PSNR corps (dB) [IC 95 %] | SSIM corps | Faux contours Canny [IC 95 %] | Erreur contours (px) | Latence (s/coupe) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Modérée** | Bruité | 31,40 [30,98 ; 31,96] | 0,7754 | 3,49 % [1,99 ; 5,00] | 0,274 | 0,000 |
| **Modérée** | NLM (`h=2.0`) | 37,25 [37,08 ; 37,43] | 0,9424 | 0,61 % [0,37 ; 0,95] | 0,417 | 0,179 |
| **Modérée** | U-Net $L_1$ | **39,80** [39,45 ; 40,03] | **0,9688** | 1,80 % [1,09 ; 2,51] | **0,201** | **0,063** |
| **Modérée** | DDPM A (DDIM-50) | 23,01 [21,83 ; 24,00] | 0,7083 | 8,23 % [6,98 ; 9,47] | 0,570 | 2,528 |
| **Modérée** | DDPM B (DDIM-50) | 34,60 [34,02 ; 35,05] | 0,9611 | 1,96 % [0,92 ; 3,10] | 0,227 | 2,528 |
| **Basse** | Bruité | 23,76 [23,33 ; 24,32] | 0,4951 | 26,96 % [15,54 ; 35,65] | 1,687 | 0,000 |
| **Basse** | NLM (`h=2.0`) | 32,33 [32,20 ; 32,48] | 0,8638 | 0,22 % [0,15 ; 0,30] | 1,227 | 0,179 |
| **Basse** | U-Net $L_1$ | **36,14** [35,90 ; 36,28] | **0,9405** | 2,57 % [1,50 ; 3,64] | **0,400** | **0,063** |
| **Basse** | DDPM A (DDIM-50) | 22,49 [21,45 ; 23,37] | 0,6846 | 10,30 % [8,52 ; 11,98] | 0,759 | 2,528 |
| **Basse** | DDPM B (DDIM-50) | 31,70 [31,41 ; 31,93] | 0,9094 | 4,45 % [2,92 ; 5,98] | 0,441 | 2,528 |

- **Variante C (travail partiel analysé) :** sur Kaggle, l'entraînement de C sous précision mixte `float16` a subi un débordement de gradient (`NaN/inf` dans `GradScaler` via la division par $\sqrt{\bar{\alpha}_t}$ aux grands pas $t$), figeant `val_mse` à `1,176` (`5,43 dB` en test). Le correctif numérique (`float32` + seuil $\bar{\alpha}_t \ge 0{,}1$) a été implémenté et validé par test unitaire (`e600919`, `0` NaN), mais n'a pas pu être ré-entraîné sur Kaggle faute de temps avant la soutenance.
- **Carte de variance (8 tirages DDIM-25, $\eta=0{,}5$) :** pour **DDPM B**, l'écart-type moyen dans le corps vaut `0,0073` (dose modérée) et `0,0100` (dose basse), localisé sur les vaisseaux pulmonaires et frontières anatomiques.
- **Limite déclarée :** une seule graine (`seed=42`) a été utilisée pour les modèles de diffusion (et le U-Net $L_1$).

---

## 4. Reproductibilité et tests

```bash
pip install -r requirements.txt
python -m pytest -v
```
Tests unitaires actuels : `16 passed` (anti-fuite patient, shapes `SharedUNet`, pipeline Radon/Poisson, diffusion A/B/C dont test `float16` AMP, métriques Canny et bootstrap).

---

## 5. Déclaration d'usage d'outils d'IA générative et de code repris

Conformément aux consignes du cours :
- **Code de départ :** squelette de requête `idc-index` issu de l'énoncé ; principes DDPM/DDIM inspirés de Ho et al. (2020) et Song et al. (2021).
- **Assistance IA :** utilisation d'un assistant IA (Antigravity / Gemini) pour l'aide à la structuration modulaire du dépôt, l'écriture des tests unitaires, le débogage numérique (`float16` AMP), le guidage Kaggle et l'aide à la mise en forme LaTeX. L'ensemble du code, des expériences Kaggle, des résultats et du rapport a été exécuté, vérifié et relu par les deux membres du groupe (voir [JOURNAL.md](JOURNAL.md) pour la chronologie complète).

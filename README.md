# MedRestore Gen — Débruitage de coupes CT par diffusion résiduelle conditionnelle

Projet universitaire (Master IA — module *IA générative visuelle*, Fiche 04).  
Auteurs : **Redda Outkida** et **Nouhaila** (soutenance : 14 décembre 2026).

> **Avertissement clinique :** ce projet est strictement académique. Aucune prétention diagnostique n'est formulée. Une dégradation simulée par bruit de Poisson sur transformée de Radon **n'est pas** équivalente à une véritable acquisition clinique faible dose.

---

## 1. Données et repli autorisé

N'ayant pas accès à la collection principale *LDCT-and-Projection-Data* dans le délai imparti, nous utilisons le **repli autorisé par la Fiche 04** :
- **Collection :** `LIDC-IDRI` (accès libre via NCI Imaging Data Commons, package `idc-index`).
- **Sous-ensemble :** 25 patients (1 série CT par patient, `instanceCount >= 40`, ordre trié fixe), 30 à 40 coupes utiles par patient.
- **Partition stricte par patient (figée avant génération des paires) :** 17 train / 3 validation / 5 test (`seed = 42`, fichier `data/metadata/splits.csv`). Le jeu de test n'est jamais utilisé pour entraîner ou régler les hyperparamètres.

### Prétraitement et cible « propre »
1. Lecture DICOM (`pydicom`), conversion en Unités Hounsfield (`pixel_array * RescaleSlope + RescaleIntercept`), tri spatial des coupes.
2. Fenêtrage HU fixe `[-1000, 1000]`, puis normalisation linéaire dans `[0, 1]`.
3. Rééchantillonnage des coupes en `256x256` (entraînement par recadrages aléatoires `128x128`).
4. Simulation faible dose : transformée de Radon (`skimage.transform.radon`, 180 angles, `mu_scale = 0.02`), bruit de **Poisson** sur les projections ($I = I_0 e^{-p}$, $N \sim \text{Poisson}(I)$, $p_{\text{bruité}} = -\ln(\max(N, 1)/I_0)$) à **deux niveaux de dose** calibrés empiriquement sur le patient `train` `LIDC-IDRI-0001` (coupe centrale) :
   - **Dose modérée (`I0 = 3.0e4`) :** PSNR = 33,50 dB, SSIM = 0,7908
   - **Dose basse (`I0 = 5.0e3`) :** PSNR = 26,14 dB, SSIM = 0,4656
   suivie d'une rétroprojection filtrée (`iradon`, filtre rampe).
5. **Référence propre :** FBP (`iradon`) du sinogramme **sans bruit** (et non l'image originale), afin que le modèle apprenne à débruiter sans devoir corriger les artefacts intrinsèques de la FBP.

---

## 2. Architecture et protocole comparatif (Phases 1 à 3)

Toutes les méthodes neuronales partagent le **même U-Net** (entraîné **depuis zéro**), les **mêmes partitions** et le **même budget d'entraînement** :
- **Référence classique :** filtre Non-Local Means (NLM).
- **Référence non générative :** U-Net de régression directe (perte L1).
- **(A)** DDPM conditionnel (coupe bruitée $y$ concaténée en entrée, perte MSE sur $\epsilon$).
- **(B)** Formulation résiduelle : prédiction de la correction $x - y$ conditionnée par $y$.
- **(C)** Formulation résiduelle + contrainte de préservation des contours (gradients Sobel pondérés par $\lambda$, réglé sur validation).

### Formulation mathématique de (A) et (B) et choix des hyperparamètres de diffusion
Les images normalisées dans $[0, 1]$ sont centrées dans $[-1, 1]$ ($x_0 = 2x - 1$, $y = 2y_{\text{bruité}} - 1$).
- **Variante (A) — DDPM conditionnel :** $x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1 - \bar{\alpha}_t}\,\varepsilon$, $\varepsilon \sim \mathcal{N}(0, I)$, et le réseau $\varepsilon_\theta([x_t, y], t)$ minimise $\|\varepsilon - \varepsilon_\theta([x_t, y], t)\|_2^2$.
- **Variante (B) — Diffusion résiduelle :** on diffuse le résidu $r_0 = x_0 - y$ ($r_t = \sqrt{\bar{\alpha}_t}\,r_0 + \sqrt{1 - \bar{\alpha}_t}\,\varepsilon$), le réseau $\varepsilon_\theta([r_t, y], t)$ minimise $\|\varepsilon - \varepsilon_\theta([r_t, y], t)\|_2^2$, et la coupe restaurée vaut $\hat{x}_0 = \text{clip}_{[-1,1]}(y + \hat{r}_0)$.
- **Calendrier et pas :** calendrier **cosinus** ($s = 0{,}008$) sur **$T = 1000$ pas** d'entraînement (évite de détruire trop tôt les basses fréquences anatomiques contrairement au calendrier linéaire), combiné à l'échantillonnage **DDIM** ($\eta = 0$, étudié sur $S \in \{10, 25, 50, 100\}$ pas) pour diviser le temps d'inférence par 10 à 100 sur Kaggle.

---

## 3. Structure du dépôt

```text
├── README.md
├── JOURNAL.md
├── requirements.txt
├── configs/                 # Fichiers YAML (données, entraînements)
├── data/metadata/           # patients_selectionnes.csv et splits.csv versionnés
├── src/
│   ├── data/                # Sélection, partition, lecture DICOM, simulation bruit, cache .npz
│   ├── models/              # U-Net partagé et modèles de diffusion
│   ├── baselines/           # Filtre classique et U-Net L1
│   └── metrics/             # PSNR, SSIM, contours, faux contours, bootstrap
├── tests/                   # Tests unitaires (anti-fuite patient, shapes, reproductibilité)
└── notebooks/               # Notebooks d'orchestration Kaggle
```

---

## 4. Déclaration d'usage d'outils d'IA générative et de code repris

Conformément aux consignes du cours :
- **Code de départ :** squelette de requête `idc-index` issu de l'énoncé du projet ; référence bibliographique à `denoising-diffusion-pytorch` (pour l'architecture DDPM en Phase 2).
- **Assistance IA :** utilisation d'un assistant IA (Antigravity / Gemini) pour l'aide à la structuration du dépôt, la rédaction modulaire, la mise en place des tests unitaires et le guidage méthodologique sur Kaggle. L'ensemble du code est revu, exécuté, vérifié et compris par les membres du groupe (voir `JOURNAL.md` pour l'historique détaillé par session).

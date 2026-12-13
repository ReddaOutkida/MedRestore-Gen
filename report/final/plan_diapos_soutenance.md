# Plan des diapositives de soutenance — MedRestore Gen

Durée cible : **15 minutes** (environ 1 min – 1 min 30 par diapositive) + questions du jury.

---

### Slide 1 — Titre et contexte
- **Titre :** *MedRestore Gen : Débruitage de coupes CT par diffusion résiduelle conditionnelle*
- **Sous-titre :** EMSI — Master 1 IA, Module *IA générative visuelle* | ETTAOUSSI Nouhaila & OUTKIDA Redda | Encadrante : Mme Oumayma OUEDRHIRI
- **Message clé :** Réduire le bruit des coupes CT faible dose sans lisser les structures ni halluciner de faux contours.

### Slide 2 — Problématique et hypothèses
- **Enjeu clinique/méthodologique :** bruit quantique de Poisson propagé en stries par FBP ; dilemme entre régression $L_1$ (PSNR élevé mais vaisseaux lissés) et génération (détails nets mais risque d'hallucination).
- **Avertissement :** aucune prétention diagnostique ; dégradation simulée.
- **3 hypothèses testées :**
  - **(H1)** Diffusion résiduelle (B) > DDPM standard (A) à budget égal.
  - **(H2)** Contrainte Sobel (C) réduit les faux contours mesurés indépendamment.
  - **(H3)** Diffusion restitue des structures plus nettes que $L_1$ malgré un PSNR potentiellement plus bas.

### Slide 3 — Données, repli LIDC-IDRI et partition anti-fuite
- **Repli autorisé :** LIDC-IDRI via `idc-index` (25 patients, 4 409 coupes DICOM brutes, jusqu'à 40 coupes utiles/patient, `256×256`).
- **Partition stricte par patient (figée avant génération) :** `17 train / 3 val / 5 test` (`splits.csv`), test automatique anti-fuite (`pytest`).
- **Simulation faible dose :** Radon (180 angles) + Poisson à 2 doses calibrées (`I0=3e4` modérée, `I0=5e3` basse) + FBP sans bruit comme cible propre.

### Slide 4 — Architecture partagée et configurations comparées
- **Équité stricte :** même `SharedUNet` (4 niveaux, attention goulot, patchs `128×128`, 50 époques, AMP, `seed=42`, ~32 min sur Tesla T4).
- **5+1 méthodes :** NLM (réglé `h=2.0` sur val), U-Net $L_1$, **(A)** DDPM conditionnel ($[x_t, y] \to \varepsilon$), **(B)** Diffusion résiduelle ($r_0 = x_0 - y$), **(C)** B + contrainte Sobel ($\lambda$).
- **Calendrier cosinus ($T=1000$) + DDIM** pour accélérer l'inférence.

### Slide 5 — Étude du compromis DDIM (Phase 2, validation)
- **Tableau / Courbe :** `10, 25, 50, 100` pas DDIM (latence `0,49 s -> 5,32 s/coupe`).
- **Choix justifié :** **DDIM-50** (`2,64 s/coupe`, `SSIM_body = 0,958 / 0,907` pour B) — 2× plus rapide que DDIM-100 pour seulement `0,002` d'écart en SSIM corps.
- **Point de contrôle :** alerte sur A (`23,5 dB`), maintien à `256×256` grâce à la stabilité et qualité de B.

### Slide 6 — Résultats quantitatifs sur le jeu de test ($n = 5$ patients, IC 95 % bootstrap)
- **Figure :** `report/phase 3/phase3_bootstrap_ci_plots.png` + tableau synthétique (`PSNR_body`, `SSIM_body`, `Faux contours Canny`, `Erreur contours`).
- **Points forts :**
  - **Confirmation nette de H1 :** B bat A de `+11,59 dB` (modérée) et `+9,21 dB` (basse) en `PSNR_body`, et passe de `8,2 % / 10,3 %` de faux contours à `1,96 % / 4,45 %`.
  - **B vs U-Net $L_1$ :** U-Net $L_1$ domine en PSNR (`39,80` / `36,14 dB`), mais B atteint un `SSIM_body` très proche (`0,9611` vs `0,9688` modérée) et une erreur de contours presque identique (`0,227` vs `0,201 px`), avec des intervalles de confiance qui se recouvrent sur le taux de faux contours.

### Slide 7 — Comparaison visuelle avec zooms pulmonaires (Test)
- **Figure :** `report/phase 3/phase3_test_comparison_zooms.png` (masquer ou annoter clairement la colonne C).
- **Observation :** NLM floute les vaisseaux (`1,23 px` d'erreur à dose basse) ; U-Net $L_1$ lisse légèrement ; DDPM B préserve le piqué des vaisseaux pulmonaires.

### Slide 8 — Hallucinations, cartes d'erreur et incertitude
- **Figures :** `report/phase 3/phase3_canny_false_contours.png` + `report/phase 3/phase3_error_and_variance_maps.png`.
- **Anti-circularité :** Canny calibré sur `val` (`sigma=1.2, 0.10/0.25, d=2 px`), distinct de Sobel.
- **Carte de variance (8 tirages DDIM-25, $\eta=0{,}5$) :** pour B, l'incertitude (`std = 0,0073` / `0,0100`) se concentre exactement sur les frontières vasculaires et anatomiques.

### Slide 9 — Analyse de la variante C (travail partiel analysé) & cas d'échec
- **Figure :** `report/phase 3/phase3_success_and_failure_cases.png`.
- **Transparence scientifique :** pourquoi C a échoué sur Kaggle (`NaN/inf` sous `GradScaler` `float16` via $1/\sqrt{\bar{\alpha}_t}$ aux grands $t$, `val_mse` figé à `1,176` -> `5,43 dB` en test), comment la cause exacte a été reproduite et corrigée (`e600919`, `0` NaN en test unitaire `float16`), et pourquoi on ne l'a pas relancé faute de temps.

### Slide 10 — Limites, conclusion et perspectives
- **Limites déclarées :** bruit simulé $\ne$ vraie faible dose clinique, aucune prétention diagnostique, 1 graine (`42`), 25 patients (5 en test).
- **Conclusion :** la diffusion résiduelle conditionnelle (B) résout l'instabilité du DDPM standard (A) à budget égal et offre une alternative générative crédible avec carte d'incertitude.
- **Perspectives :** ré-entraînement de C avec le correctif AMP validé, évaluation multi-graines et validation sur de vraies acquisitions LDCT cliniques.

# Questions probables du jury et réponses courtes — MedRestore Gen

### 1. Pourquoi utiliser LIDC-IDRI avec du bruit simulé au lieu de vraies données faible dose ?
La collection *LDCT-and-Projection-Data* demande un accord d'utilisation non obtenu dans nos délais. Nous avons donc utilisé le **repli autorisé par l'énoncé** (LIDC-IDRI via NCI IDC). Nous déclarons explicitement que le bruit de Poisson simulé sur projections de Radon ne remplace pas une véritable acquisition clinique faible dose et que le projet n'a aucune prétention diagnostique.

### 2. Pourquoi utiliser la FBP du sinogramme sans bruit comme référence « propre » plutôt que l'image DICOM originale ?
L'opérateur FBP (`radon` + `iradon` sur 180 angles) introduit de légers artefacts de discrétisation géométrique. Si la cible était l'image originale, le réseau apprendrait à corriger les artefacts de la FBP elle-même ; en prenant la FBP sans bruit comme cible, on isole strictement le débruitage du bruit de Poisson.

### 3. Comment garantissez-vous qu'il n'y a aucune fuite de données entre entraînement, validation et test ?
La partition (`17 train / 3 val / 5 test`) est faite **au niveau patient** (et non par coupe, car des coupes voisines d'un même patient sont très corrélées), figée dans `splits.csv` avant toute simulation, et vérifiée par un test unitaire automatique (`pytest`). Les seuils NLM (`h=2.0`) et Canny (`0.10 / 0.25`) ont été fixés uniquement sur la validation, et le test n'a été ouvert qu'à la toute fin.

### 4. Pourquoi ajouter des métriques sur un masque du corps en plus de l'image entière ?
Environ la moitié d'une coupe CT thoracique est constituée d'air extérieur (`-1000 HU`, proche de 0), très facile à prédire et qui gonfle artificiellement le PSNR global. Le masque corporel (`> -900 HU` avec remplissage des cavités pulmonaires) mesure la fidélité réelle sur les tissus et les poumons.

### 5. Pourquoi la diffusion résiduelle (B) bat-elle le DDPM standard (A) de plus de +11 dB à budget égal ?
Dans **(A)**, le modèle doit régénérer toute l'anatomie depuis un bruit gaussien pur $x_T$, ce qui provoque des dérives globales d'intensité d'une coupe à l'autre en 50 époques sur patchs `128×128`. Dans **(B)**, la diffusion ne modélise que la correction résiduelle $r_0 = x_0 - y$ et s'ancre directement sur l'anatomie de $y$ ($\hat{x}_0 = y + \hat{r}_0$), ce qui stabilise l'échelle HU dès les premières époques.

### 6. Le U-Net $L_1$ a un meilleur PSNR que DDPM B (39,8 vs 34,6 dB) : quel est l'intérêt de la diffusion ?
Le U-Net $L_1$ minimise l'erreur pixel moyenne, ce qui produit un lissage des fins vaisseaux pulmonaires (comportement classique de régression déterministe). DDPM B obtient un **SSIM corporel très proche** (`0,961` vs `0,969`) et une erreur de contours quasi égale (`0,227` vs `0,201 px`), tout en restituant des textures plus nettes et en fournissant une **carte d'incertitude** (variance sur 8 tirages) impossible à obtenir avec un modèle déterministe.

### 7. Comment avez-vous évité la circularité d'évaluation pour le taux de faux contours ?
La perte de la variante (C) utilise les gradients de **Sobel**, tandis que l'évaluation finale mesure les faux contours avec un détecteur strictement différent — le détecteur de **Canny** — dont les seuils (`0,10 / 0,25`) et la tolérance ($d = 2$ pixels) ont été fixés sur la validation avant d'ouvrir le test.

### 8. Pourquoi NLM a-t-il un taux de faux contours plus faible que U-Net $L_1$ et DDPM B (0,22 % à dose basse) ?
Parce que NLM (`h=2.0`) sur-lisse fortement à dose basse : il ne crée presque aucun faux contour, **mais il efface de vrais contours**, ce qui se voit immédiatement sur son **erreur symétrique de contours très élevée** (`1,227 px` contre `0,400 px` pour $L_1$ et `0,441 px` pour B) et son SSIM plus bas (`0,864`). Il faut donc toujours lire le taux de faux contours *avec* l'erreur de contours / le rappel F1.

### 9. Pourquoi la variante C a-t-elle donné 5,43 dB sur Kaggle et comment l'expliquez-vous ?
L'ablation et les logs ont montré une perte `val_mse` figée à `1,17612` dès l'époque 1 : en précision mixte (`float16` + `GradScaler` à `65 536`), le calcul de $\hat{x}_0$ divisait par $\sqrt{\bar{\alpha}_t} \approx 5\cdot 10^{-5}$ aux grands pas $t$, provoquant un débordement `NaN/inf` dans les gradients et le saut de toutes les mises à jour par `GradScaler`. Nous avons reproduit et corrigé ce bug (`float32` pour Sobel + masquage $\bar{\alpha}_t \ge 0{,}1$, vérifié par test unitaire à `0` NaN), et présenté C honnêtement comme travail partiel analysé par contrainte de temps.

### 10. Quelle est la justification de DDIM-50 et pourquoi les IC 95 % bootstrap se recouvrent-ils parfois ?
L'étude DDIM (`10, 25, 50, 100` pas) montre qu'au-delà de `50` pas (`2,64 s/coupe`), doubler le temps vers `100` pas (`5,32 s`) n'apporte que `+0,002` à `+0,007` de SSIM corps. Les intervalles de confiance à 95 % par bootstrap sont calculés sur $n = 5$ patients indépendants : leur recouvrement (par ex. entre $L_1$ et B sur le taux de faux contours) nous interdit de conclure à un écart statistiquement significatif sur cet effectif, conformément à la rigueur demandée.

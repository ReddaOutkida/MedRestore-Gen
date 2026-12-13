# Fiche de Données (Data Card) — MedRestore Gen

## 1. Identification et source
- **Nom du jeu dérivé :** Sous-ensemble LIDC-IDRI avec simulation faible dose (*MedRestore Gen*).
- **Collection source :** *LIDC-IDRI* (*Lung Image Database Consortium and Image Database Resource Initiative*), hébergée sur TCIA (DOI : `10.7937/K9/TCIA.2015.LO9QL9SX`) et accédée via *NCI Imaging Data Commons* (`idc-index == 0.13.5`).
- **Statut de repli :** Repli autorisé par la Fiche 04, la collection *LDCT-and-Projection-Data* étant soumise à un accord d'utilisation non obtenu dans le délai du projet.
- **Licence source :** CC BY 3.0. **Aucune donnée DICOM brute ni image source n'est redistribuée dans ce dépôt.**

## 2. Composition de la cohorte et partitions
- **Effectif :** 25 patients distincts (`LIDC-IDRI-0001` à `LIDC-IDRI-0025`), 1 série CT originale par patient (`Modality='CT'`, `analysis_result_id IS NULL`, `instanceCount >= 40`), sélectionnés par ordre trié déterministe `["PatientID", "SeriesInstanceUID"]`.
- **Volume brut :** 4 409 coupes DICOM (~2,32 Go).
- **Coupes retenues après prétraitement :** jusqu'à 40 coupes axiales utiles par patient (coupes contenant `>= 15 %` de pixels `> -900 HU` et `std > 20 HU`, sous-échantillonnées uniformément).
- **Partitions strictement par patient (`seed = 42`, [data/metadata/splits.csv](data/metadata/splits.csv)) :**
  - **Train (17 patients, 3 026 coupes brutes) :** `0001, 0004, 0006, 0007, 0008, 0010, 0011, 0012, 0013, 0016, 0017, 0018, 0019, 0020, 0021, 0022, 0025`.
  - **Validation (3 patients, 482 coupes brutes → 120 coupes utiles = 240 paires) :** `0003, 0015, 0024`.
  - **Test (5 patients, 901 coupes brutes → 200 coupes utiles = 400 paires) :** `0002, 0005, 0009, 0014, 0023`.

## 3. Prétraitement et génération des paires
1. Lecture DICOM (`pydicom`), tri axial (`ImagePositionPatient[2]` / `InstanceNumber`), conversion HU (`pixel_array * RescaleSlope + RescaleIntercept`).
2. Fenêtrage HU fixe `[-1000, 1000]`, normalisation linéaire `[0, 1]`, rééchantillonnage bilinéaire `256×256`.
3. Simulation physique faible dose : conversion $\mu = 0{,}02 \cdot x_{\text{norm}}$, transformée de Radon (`180` angles sur `[0°, 180°)`), bruit de Poisson $N \sim \text{Poisson}(I_0 e^{-p})$, $\tilde{p} = -\ln(\max(N, 1)/I_0)$, FBP (`iradon`, filtre rampe).
4. **Deux niveaux de dose calibrés sur `LIDC-IDRI-0001` :** dose modérée ($I_0 = 3 \times 10^4$) et dose basse ($I_0 = 5 \times 10^3$).
5. **Cible propre :** FBP du sinogramme sans bruit (évite l'apprentissage des artefacts propres à la FBP).
6. Format de cache local : `.npz` par patient (`clean`, `noisy_moderate`, `noisy_low` en `float32`).

## 4. Limites, biais et usage prévu
- **Simulation vs clinique :** le bruit simulé sur projections parallèles 2D ne reproduit pas la géométrie hélicoïdale, la modulation de courant ni le bruit électronique d'un vrai scanner faible dose clinique.
- **Usage interdit :** aucune prétention diagnostique ou médicale. Usage exclusivement académique pour l'étude comparative de méthodes génératives de restauration.

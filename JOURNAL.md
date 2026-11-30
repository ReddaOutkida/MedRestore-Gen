# Journal de bord — MedRestore Gen

Suivi chronologique des sessions de travail (aide à la traçabilité et à la déclaration d'usage d'IA).

| Date | Phase | Ce qui a été fait | Ce qui reste à faire | Temps GPU Kaggle |
| :--- | :--- | :--- | :--- | :--- |
| 2026-11-30 | Phase 1 | Validation du plan, inspection de `idc-index` 0.13.5 sur Kaggle, téléchargement des 25 patients LIDC-IDRI (2,32 Go), création du repo Git, pipeline DICOM/Radon/cache `.npz`, U-Net partagé, NLM, `train_l1.py`, `eval_phase1.py`, partition figée `splits.csv` (17/3/5) et tests unitaires passés. | Calibrer $I_0$ sur 1 coupe `train` sur Kaggle, construire le cache `.npz` (train/val), lancer `fast-dev-run`, entraîner U-Net L1 et générer tableau/figure Phase 1. | 0 h 00 (CPU uniquement) |
| 2026-11-30 | Phase 1 | Calibration empirique sur `LIDC-IDRI-0001` (`I0=3e4` modérée, `I0=5e3` basse), cache `.npz` (17 train / 3 val), `fast_dev_run` + entraînement U-Net L1 (`seed=42`, 50 époques sur Tesla T4) et évaluation validation (Bruité vs NLM vs U-Net L1 + figures). | Présenter les livrables Phase 1 à l'encadrante et attendre validation pour lancer la Phase 2 (DDPM A et B). | 0 h 32 (Tesla T4) |

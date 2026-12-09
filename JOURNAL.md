# Journal de bord — MedRestore Gen

Suivi chronologique des sessions de travail (aide à la traçabilité et à la déclaration d'usage d'IA).

| Date | Phase | Ce qui a été fait | Ce qui reste à faire | Temps GPU Kaggle |
| :--- | :--- | :--- | :--- | :--- |
| 2026-11-30 | Phase 1 | Validation du plan, inspection de `idc-index` 0.13.5 sur Kaggle, téléchargement des 25 patients LIDC-IDRI (2,32 Go), création du repo Git, pipeline DICOM/Radon/cache `.npz`, U-Net partagé, NLM, `train_l1.py`, `eval_phase1.py`, partition figée `splits.csv` (17/3/5) et tests unitaires passés. | Calibrer $I_0$ sur 1 coupe `train` sur Kaggle, construire le cache `.npz` (train/val), lancer `fast-dev-run`, entraîner U-Net L1 et générer tableau/figure Phase 1. | 0 h 00 (CPU uniquement) |
| 2026-12-01 | Phase 1 | Run propre 50 époques complètes U-Net L1 (`seed=42`, Tesla T4, `1932,37 s`) + sauvegarde `best.pt`, `history.json` et figures (`41,48 dB` modérée, `38,10 dB` basse). | Évaluer avec masque du corps et réglage NLM sur validation. | 0 h 32 (Tesla T4) |
| 2026-12-01 | Phase 1 | Évaluation Phase 1 enrichie (CPU, 0 h GPU) : réglage NLM sur val (`h_factor=2,0` optimal, `38,41 dB` modérée / `32,88 dB` basse), ajout métriques sur masque du corps (`ssim_body` : `0,9679` modérée / `0,9391` basse pour U-Net L1) et agrégation par patient (`n=3`) et par coupe (`n=120`). | Afficher `val_metrics_phase1_by_patient.csv` complet, présenter à l'encadrante et attendre « Phase 1 validée ». | 0 h 00 (CPU) |
| 2026-12-09 | Phase 2 | Implémentation Phase 2 : `diffusion.py` (DDPM A, résiduel B, calendrier cosinus, DDIM), `train_diffusion.py` (EMA, AMP, checkpoints), `eval_phase2.py` et tests unitaires (`12 passed` localement). | Lancer test rapide puis entraîner A et B + étude DDIM sur Kaggle (Tesla T4). | 0 h 00 (local CPU) |

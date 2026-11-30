"""Sélection reproductible et téléchargement de 25 séries CT LIDC-IDRI via idc-index."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def select_lidc_series(client, num_patients: int = 25, min_slices: int = 40) -> pd.DataFrame:
    """Sélectionne 1 série CT originale par patient (ordre fixe et reproductible)."""
    query = f"""
    SELECT PatientID, SeriesInstanceUID, instanceCount, series_size_MB
    FROM index
    WHERE collection_id='lidc_idri'
      AND Modality='CT'
      AND analysis_result_id IS NULL
      AND instanceCount >= {int(min_slices)}
    """
    series = client.sql_query(query)
    selected = (
        series.sort_values(["PatientID", "SeriesInstanceUID"])
        .drop_duplicates(subset=["PatientID"], keep="first")
        .head(num_patients)
        .reset_index(drop=True)
    )
    if len(selected) < num_patients:
        raise RuntimeError(
            f"Seulement {len(selected)} patients trouvés (attendu {num_patients})."
        )
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Télécharger 25 patients CT LIDC-IDRI via idc-index.")
    parser.add_argument("--output-csv", default="data/metadata/patients_selectionnes.csv")
    parser.add_argument("--download-dir", default="./data_lidc")
    parser.add_argument("--num-patients", type=int, default=25)
    parser.add_argument("--min-slices", type=int, default=40)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    from idc_index import IDCClient

    client = IDCClient.client()
    sel = select_lidc_series(
        client,
        num_patients=args.num_patients,
        min_slices=args.min_slices,
    )
    csv_path = Path(args.output_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    sel.to_csv(csv_path, index=False)

    total_mb = float(sel["series_size_MB"].sum())
    print(f"Sélection sauvegardée : {csv_path} ({len(sel)} patients, ~{total_mb / 1024:.2f} Go)")

    client.download_from_selection(
        seriesInstanceUID=sel["SeriesInstanceUID"].tolist(),
        downloadDir=args.download_dir,
        dry_run=args.dry_run,
        analysis_results="exclude",
    )


if __name__ == "__main__":
    main()

"""Gestion reproductible de la partition par patient (train / val / test)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


VALID_SPLITS = ("train", "val", "test")


def assert_no_patient_leakage(
    df_splits: pd.DataFrame,
    expected_counts: dict[str, int] | None = None,
) -> None:
    """Vérifie qu'aucun patient ni aucune série n'apparaît dans plusieurs partitions."""
    required_cols = {"PatientID", "SeriesInstanceUID", "split"}
    missing = required_cols - set(df_splits.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans splits: {sorted(missing)}")

    if df_splits["PatientID"].isna().any() or df_splits["SeriesInstanceUID"].isna().any():
        raise ValueError("PatientID ou SeriesInstanceUID contient des valeurs nulles.")

    if df_splits["PatientID"].duplicated().any():
        dups = df_splits[df_splits["PatientID"].duplicated()]["PatientID"].tolist()
        raise AssertionError(f"Fuite détectée : patients dupliqués {dups}")

    if df_splits["SeriesInstanceUID"].duplicated().any():
        raise AssertionError("Fuite détectée : SeriesInstanceUID dupliqué.")

    observed_splits = set(df_splits["split"].unique())
    if not observed_splits.issubset(set(VALID_SPLITS)):
        raise ValueError(f"Noms de partitions invalides : {observed_splits}")

    by_split = {s: set(df_splits.loc[df_splits["split"] == s, "PatientID"]) for s in VALID_SPLITS}
    for i, s1 in enumerate(VALID_SPLITS):
        for s2 in VALID_SPLITS[i + 1 :]:
            overlap = by_split[s1] & by_split[s2]
            if overlap:
                raise AssertionError(f"Fuite patient entre '{s1}' et '{s2}': {sorted(overlap)}")

    if expected_counts is not None:
        for split_name, expected in expected_counts.items():
            actual = len(by_split.get(split_name, set()))
            if actual != expected:
                raise ValueError(
                    f"Effectif inattendu pour '{split_name}': attendu {expected}, obtenu {actual}"
                )


def create_patient_splits(
    patients_csv: str | Path,
    output_csv: str | Path,
    n_train: int = 17,
    n_val: int = 3,
    n_test: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Crée et sauvegarde une partition stricte et reproductible par patient."""
    df = pd.read_csv(patients_csv)
    if "PatientID" not in df.columns or "SeriesInstanceUID" not in df.columns:
        raise ValueError("Le CSV d'entrée doit contenir 'PatientID' et 'SeriesInstanceUID'.")

    df = df.drop_duplicates(subset=["PatientID"]).sort_values("PatientID").reset_index(drop=True)
    total_expected = n_train + n_val + n_test
    if len(df) != total_expected:
        raise ValueError(
            f"Nombre de patients ({len(df)}) != somme des partitions ({total_expected})."
        )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(df))

    split_labels = np.empty(len(df), dtype=object)
    split_labels[perm[:n_train]] = "train"
    split_labels[perm[n_train : n_train + n_val]] = "val"
    split_labels[perm[n_train + n_val :]] = "test"

    out = df[["PatientID", "SeriesInstanceUID"]].copy()
    out["split"] = split_labels
    out = out.sort_values(["split", "PatientID"]).reset_index(drop=True)

    assert_no_patient_leakage(
        out,
        expected_counts={"train": n_train, "val": n_val, "test": n_test},
    )

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    return out


def load_splits(splits_csv: str | Path, split_name: str | None = None) -> pd.DataFrame:
    """Charge splits.csv en vérifiant l'absence de fuite patient."""
    df = pd.read_csv(splits_csv)
    assert_no_patient_leakage(df)
    if split_name is not None:
        if split_name not in VALID_SPLITS:
            raise ValueError(f"split_name invalide: {split_name}")
        return df[df["split"] == split_name].reset_index(drop=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Générer la partition figée train/val/test par patient.")
    parser.add_argument("--patients-csv", default="data/metadata/patients_selectionnes.csv")
    parser.add_argument("--output-csv", default="data/metadata/splits.csv")
    parser.add_argument("--n-train", type=int, default=17)
    parser.add_argument("--n-val", type=int, default=3)
    parser.add_argument("--n-test", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = create_patient_splits(
        patients_csv=args.patients_csv,
        output_csv=args.output_csv,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        seed=args.seed,
    )
    print(out["split"].value_counts().to_dict())
    print(f"Partition figée écrite dans {args.output_csv}")


if __name__ == "__main__":
    main()

"""Tests unitaires pour la partition par patient (anti-fuite et reproductibilité)."""

from pathlib import Path

import pandas as pd
import pytest

from src.data.splits import assert_no_patient_leakage, create_patient_splits


def _make_dummy_patients_csv(path: Path, n: int = 25) -> Path:
    df = pd.DataFrame(
        {
            "PatientID": [f"LIDC-IDRI-{i:04d}" for i in range(1, n + 1)],
            "SeriesInstanceUID": [f"1.2.3.{i}" for i in range(1, n + 1)],
        }
    )
    df.to_csv(path, index=False)
    return path


def test_splits_counts_and_no_leakage(tmp_path: Path) -> None:
    patients_csv = _make_dummy_patients_csv(tmp_path / "patients.csv", n=25)
    out_csv = tmp_path / "splits.csv"
    df = create_patient_splits(patients_csv, out_csv, n_train=17, n_val=3, n_test=5, seed=42)

    assert_no_patient_leakage(df, expected_counts={"train": 17, "val": 3, "test": 5})
    assert len(df) == 25


def test_splits_reproducibility_regardless_of_input_order(tmp_path: Path) -> None:
    p1 = _make_dummy_patients_csv(tmp_path / "p1.csv", n=25)
    df_rev = pd.read_csv(p1).iloc[::-1].reset_index(drop=True)
    p2 = tmp_path / "p2.csv"
    df_rev.to_csv(p2, index=False)

    s1 = create_patient_splits(p1, tmp_path / "s1.csv", seed=42)
    s2 = create_patient_splits(p2, tmp_path / "s2.csv", seed=42)
    pd.testing.assert_frame_equal(s1, s2)


def test_leakage_detection_raises() -> None:
    df_bad = pd.DataFrame(
        {
            "PatientID": ["P1", "P1", "P2"],
            "SeriesInstanceUID": ["S1", "S2", "S3"],
            "split": ["train", "test", "val"],
        }
    )
    with pytest.raises(AssertionError, match="Fuite"):
        assert_no_patient_leakage(df_bad)


def test_committed_splits_csv_has_no_leakage() -> None:
    splits_path = Path("data/metadata/splits.csv")
    assert splits_path.exists(), "data/metadata/splits.csv doit être présent et figé."
    df = pd.read_csv(splits_path)
    assert_no_patient_leakage(df, expected_counts={"train": 17, "val": 3, "test": 5})

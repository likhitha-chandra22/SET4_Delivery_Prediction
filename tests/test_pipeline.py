
import pandas as pd
from pathlib import Path

def test_dataset_loading():
    data_path = Path(__file__).resolve().parents[1] / "set4_delivery_status.csv"
    df = pd.read_csv(data_path)

    assert df.shape == (650, 7)
    assert "delivery_status" in df.columns


def test_target_values():
    data_path = Path(__file__).resolve().parents[1] / "set4_delivery_status.csv"
    df = pd.read_csv(data_path)

    assert set(df["delivery_status"].unique()) == {"on_time", "delayed"}


def test_missing_values():
    data_path = Path(__file__).resolve().parents[1] / "set4_delivery_status.csv"
    df = pd.read_csv(data_path)

    assert df.isnull().sum().sum() == 0

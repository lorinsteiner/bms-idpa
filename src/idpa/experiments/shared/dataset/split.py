from pathlib import Path

import pandas as pd

from idpa.lib.files import read_csv_dataframe

SPLIT_SEED = 20261221
VALIDATION_PER_CLASS = 1000

# split.py lives 5 folders below the project root (src/idpa/experiments/shared/dataset/)
PROJECT_ROOT = Path(__file__).resolve().parents[5]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_TRAIN_CSV = RAW_DIR / "fashion-mnist_train.csv"
RAW_TEST_CSV = RAW_DIR / "fashion-mnist_test.csv"
TRAIN_CSV = DATA_DIR / "train.csv"
VALIDATION_CSV = DATA_DIR / "validation.csv"
TEST_CSV = DATA_DIR / "test.csv"


def split_train_validation(
    df: pd.DataFrame, seed: int
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    """Split df into train and validation sets with VALIDATION_PER_CLASS rows per
    class."""
    validation = df.groupby("label").sample(n=VALIDATION_PER_CLASS, random_state=seed)
    train = df.drop(validation.index)
    return train, validation


def create_split_files() -> None:
    """Create the train, validation and test CSVs from the raw Fashion-MNIST data."""
    raw_train = read_csv_dataframe(RAW_TRAIN_CSV)
    raw_test = read_csv_dataframe(RAW_TEST_CSV)
    train, validation = split_train_validation(raw_train, SPLIT_SEED)

    train.to_csv(TRAIN_CSV, index=False)
    validation.to_csv(VALIDATION_CSV, index=False)
    raw_test.to_csv(TEST_CSV, index=False)

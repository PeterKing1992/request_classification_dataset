import os
from posixpath import split
from datasets import load_dataset

import pandas as pd


def download_banking77(portion="train"):
    filename = "banking77.csv" if portion == "train" else "banking77_test.csv"
    dataset_path = os.path.join(os.path.dirname(__file__), filename)
    if os.path.isfile(dataset_path):
        return dataset_path

    dataset = load_dataset("PolyAI/banking77", split=portion)
    dataset.to_pandas().to_csv(dataset_path, index=False)
    return dataset_path


def load_banking77(portion="train"):
    return pd.read_csv(download_banking77(portion))

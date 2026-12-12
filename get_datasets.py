import os

import pandas as pd


def download_banking77():
    dataset_path = os.path.join(os.path.dirname(__file__), 'banking77.csv')
    if os.path.isfile(dataset_path):
        return dataset_path

    from datasets import load_dataset

    train = load_dataset("PolyAI/banking77", split="train")
    train.to_pandas().to_csv(dataset_path, index=False)
    return dataset_path


def load_banking77():
    dataset_path = os.path.join(os.path.dirname(__file__), 'banking77.csv')
    
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"The dataset file was not found at {dataset_path}")
    
    df = pd.read_csv(dataset_path)
    
    return df

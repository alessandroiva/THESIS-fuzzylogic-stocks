import os
import pandas as pd

def read_series(name: str) -> pd.DataFrame:
    """
    Reads the weekly csv data for the given stock name.
    Expects a 'time_series' directory in the current working directory.
    """
    folder = os.path.join(os.getcwd(), 'time_series')
    file_path = os.path.join(folder, f'{name}_weekly.csv')
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found: {file_path}")
    return pd.read_csv(file_path)

def train_test_split(indicator_matrix: pd.DataFrame, train_split: float, index: str) -> pd.DataFrame:
    """
    Splits the dataframe into train or test set based on the split percentage.
    """
    split_idx = int(len(indicator_matrix) * train_split)
    
    if index == 'train':
        return indicator_matrix[:split_idx]
    elif index == 'test':
        return indicator_matrix[split_idx:]
    else:
        raise ValueError("index argument must be 'train' or 'test'")

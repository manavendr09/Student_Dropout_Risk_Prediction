import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler

class MultimodalDropoutDataset(Dataset):
    """
    Multimodal Dataset for predicting student dropout risk.
    Currently assumes tabular data is available, and mocks time-series
    and textual data if their paths are not provided or files are missing.
    """
    def __init__(self, tabular_csv_path, time_series_path=None, nlp_path=None, is_train=True):
        self.tabular_df = pd.read_csv(tabular_csv_path)
        
        # Ensure Target is numeric (0, 1, 2)
        # If the target in CSV is e.g. "Low", "Medium", "High", we would map it here.
        # Assuming Target is already 0, 1, 2 or similar numeric form as seen in the raw file.
        
        # Separate features and target
        if 'Target' in self.tabular_df.columns:
            self.targets = self.tabular_df['Target'].values
            self.tabular_features = self.tabular_df.drop(columns=['Target'])
        else:
            self.targets = np.zeros(len(self.tabular_df)) # placeholder for test set without targets
            self.tabular_features = self.tabular_df
            
        # Basic preprocessing (standard scaling)
        # In a real pipeline, you'd fit on train and transform on val/test
        self.scaler = StandardScaler()
        self.tabular_features = self.scaler.fit_transform(self.tabular_features.values)
        
        self.time_series_path = time_series_path
        self.nlp_path = nlp_path
        self.is_train = is_train
        
        # Determine number of tabular features
        self.num_tabular_features = self.tabular_features.shape[1]

    def __len__(self):
        return len(self.tabular_df)

    def __getitem__(self, idx):
        # 1. Tabular Data
        tab_feats = torch.tensor(self.tabular_features[idx], dtype=torch.float32)
        
        # 2. Time-Series Data (Attendance)
        # Mocking this if not available: e.g., 30 timesteps, 5 features per timestep
        if self.time_series_path and os.path.exists(self.time_series_path):
            # TODO: Load real time series data for this idx
            ts_feats = torch.zeros((30, 5), dtype=torch.float32)
        else:
            ts_feats = torch.randn((30, 5), dtype=torch.float32)
            
        # 3. NLP Data (Counsellor Notes)
        # Mocking this if not available: e.g., a simple sequence of 50 token IDs
        if self.nlp_path and os.path.exists(self.nlp_path):
            # TODO: Load real tokenized text for this idx
            text_tokens = torch.zeros((50,), dtype=torch.long)
        else:
            text_tokens = torch.randint(1, 1000, (50,), dtype=torch.long)
            
        target = torch.tensor(self.targets[idx], dtype=torch.long)
        
        return {
            'tabular': tab_feats,
            'time_series': ts_feats,
            'text': text_tokens,
            'target': target
        }

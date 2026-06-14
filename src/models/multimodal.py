import torch
import torch.nn as nn
import torch.nn.functional as F

class TabularBranch(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, output_dim=64):
        super(TabularBranch, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.bn2 = nn.BatchNorm1d(output_dim)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.fc2(x)))
        return x

class TimeSeriesBranch(nn.Module):
    def __init__(self, input_size=5, hidden_size=64, num_layers=2, output_dim=64):
        super(TimeSeriesBranch, self).__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, 
                            num_layers=num_layers, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(hidden_size, output_dim)

    def forward(self, x):
        # x shape: (batch, seq_len, features)
        lstm_out, (h_n, c_n) = self.lstm(x)
        # Use the last hidden state
        last_hidden = h_n[-1]
        x = F.relu(self.fc(last_hidden))
        return x

class NLPBranch(nn.Module):
    def __init__(self, vocab_size=1000, embedding_dim=128, hidden_dim=64, output_dim=64):
        super(NLPBranch, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        # A simple Text CNN or LSTM could go here. Let's use a simple Global Average Pooling for baseline.
        self.fc1 = nn.Linear(embedding_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # x shape: (batch, seq_len)
        embedded = self.embedding(x) # (batch, seq_len, emb_dim)
        # Global Average Pooling
        pooled = embedded.mean(dim=1) # (batch, emb_dim)
        
        x = F.relu(self.fc1(pooled))
        x = F.relu(self.fc2(x))
        return x

class DropoutPredictionModel(nn.Module):
    def __init__(self, num_tabular_features, num_classes=3):
        super(DropoutPredictionModel, self).__init__()
        
        # Branch Definitions
        self.tabular_branch = TabularBranch(input_dim=num_tabular_features, output_dim=64)
        self.ts_branch = TimeSeriesBranch(input_size=5, output_dim=64)
        self.nlp_branch = NLPBranch(vocab_size=1000, output_dim=64)
        
        # Fusion Layer
        fusion_dim = 64 + 64 + 64
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, tabular_x, ts_x, nlp_x):
        # Forward pass through individual branches
        tab_out = self.tabular_branch(tabular_x)
        ts_out = self.ts_branch(ts_x)
        nlp_out = self.nlp_branch(nlp_x)
        
        # Late Fusion
        fused = torch.cat((tab_out, ts_out, nlp_out), dim=1)
        
        # Final Classification
        logits = self.classifier(fused)
        return logits

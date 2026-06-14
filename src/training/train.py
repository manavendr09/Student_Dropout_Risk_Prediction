import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

import sys
# Ensure src can be imported
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.data.dataset import MultimodalDropoutDataset
from src.models.multimodal import DropoutPredictionModel
from src.utils.metrics import calculate_metrics, AverageMeter
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

def train_model(
    tabular_csv_path,
    time_series_path=None,
    nlp_path=None,
    batch_size=32,
    epochs=10,
    learning_rate=1e-3,
    save_dir='models/checkpoints'
):
    os.makedirs(save_dir, exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Prepare Data
    dataset = MultimodalDropoutDataset(
        tabular_csv_path=tabular_csv_path,
        time_series_path=time_series_path,
        nlp_path=nlp_path
    )
    
    # Simple split for demonstration (in practice, use a proper train/val split like sklearn train_test_split)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # 2. Initialize Model
    # Assumes dataset has tabular_features attribute
    model = DropoutPredictionModel(
        num_tabular_features=dataset.num_tabular_features, 
        num_classes=3  # Competition requires 3 classes: Low / Medium / High risk
    ).to(device)
    
    # 3. Optimizer & Loss
    # We could calculate class weights here based on `dataset.targets` to handle imbalance
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    best_f1 = 0.0
    patience_counter = 0
    patience_limit = 3
    
    # Tracking metrics for plotting
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    
    # 4. Training Loop
    for epoch in range(epochs):
        model.train()
        train_loss = AverageMeter()
        
        print(f"\nEpoch {epoch+1}/{epochs}")
        pbar = tqdm(train_loader, desc="Training")
        
        all_train_preds = []
        all_train_targets = []
        
        for batch in pbar:
            tabular_x = batch['tabular'].to(device)
            ts_x = batch['time_series'].to(device)
            nlp_x = batch['text'].to(device)
            targets = batch['target'].to(device)
            
            optimizer.zero_grad()
            
            logits = model(tabular_x, ts_x, nlp_x)
            loss = criterion(logits, targets)
            
            loss.backward()
            optimizer.step()
            
            train_loss.update(loss.item(), targets.size(0))
            
            preds = torch.argmax(logits, dim=1)
            all_train_preds.extend(preds.cpu().numpy())
            all_train_targets.extend(targets.cpu().numpy())
            
            pbar.set_postfix({'Loss': f"{train_loss.avg:.4f}"})
            
        train_metrics = calculate_metrics(all_train_targets, all_train_preds)
        
        # 5. Validation Loop
        model.eval()
        val_loss = AverageMeter()
        all_val_preds = []
        all_val_targets = []
        
        with torch.no_grad():
            for batch in val_loader:
                tabular_x = batch['tabular'].to(device)
                ts_x = batch['time_series'].to(device)
                nlp_x = batch['text'].to(device)
                targets = batch['target'].to(device)
                
                logits = model(tabular_x, ts_x, nlp_x)
                loss = criterion(logits, targets)
                
                val_loss.update(loss.item(), targets.size(0))
                
                preds = torch.argmax(logits, dim=1)
                all_val_preds.extend(preds.cpu().numpy())
                all_val_targets.extend(targets.cpu().numpy())
                
        val_metrics = calculate_metrics(all_val_targets, all_val_preds)
        val_f1 = val_metrics['f1_score']
        
        print(f"Train Loss: {train_loss.avg:.4f} | Train Acc: {train_metrics['accuracy']:.4f} | Train F1: {train_metrics['f1_score']:.4f}")
        print(f"Val Loss: {val_loss.avg:.4f} | Val Acc: {val_metrics['accuracy']:.4f} | Val F1: {val_f1:.4f}")
        
        history['train_loss'].append(train_loss.avg)
        history['val_loss'].append(val_loss.avg)
        history['train_acc'].append(train_metrics['accuracy'])
        history['val_acc'].append(val_metrics['accuracy'])
        
        # 6. Checkpointing and Early Stopping
        if val_f1 > best_f1:
            best_f1 = val_f1
            patience_counter = 0
            save_path = os.path.join(save_dir, 'best_model.pth')
            torch.save(model.state_dict(), save_path)
            print(f"--> Saved best model to {save_path}")
            
            # Save best confusion matrix
            best_cm = val_metrics['confusion_matrix']
        else:
            patience_counter += 1
            if patience_counter >= patience_limit:
                print("Early stopping triggered.")
                break

    # 7. Plot and save results
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.legend()
    plt.title('Loss Curve')
    
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Acc')
    plt.plot(history['val_acc'], label='Val Acc')
    plt.legend()
    plt.title('Accuracy Curve')
    plt.savefig('models/training_curves.png')
    plt.close()

    plt.figure(figsize=(6, 5))
    sns.heatmap(best_cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix (Validation)')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.savefig('models/confusion_matrix.png')
    plt.close()
    print("Saved training curves and confusion matrix to models/")

if __name__ == "__main__":
    # Test run
    # Assume data is located at the absolute path specified
    tabular_csv_path = r"c:\Users\manav\OneDrive\Documents\Desktop\retina_AI\data\raw\students_df_cleaned.csv"
    train_model(tabular_csv_path=tabular_csv_path, epochs=2)

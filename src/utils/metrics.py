import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

def calculate_metrics(y_true, y_pred):
    """
    Calculate classification metrics for model evaluation.
    
    Args:
        y_true (list or np.array): Ground truth labels
        y_pred (list or np.array): Predicted labels
        
    Returns:
        dict: A dictionary containing accuracy, macro-f1, and confusion matrix
    """
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro')
    cm = confusion_matrix(y_true, y_pred)
    
    return {
        'accuracy': acc,
        'f1_score': f1,
        'confusion_matrix': cm
    }

class AverageMeter(object):
    """Computes and stores the average and current value.
       Useful for tracking loss over epochs."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

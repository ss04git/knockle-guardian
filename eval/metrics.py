from sklearn.metrics import roc_auc_score, average_precision_score
import numpy as np

def auroc(y_true, y_prob):
    return roc_auc_score(y_true, y_prob)

def aupr(y_true, y_prob):
    return average_precision_score(y_true, y_prob)

def average_lead_time(first_true_pos_turns):
    arr = np.array(first_true_pos_turns, dtype=float)
    return float(np.nanmean(arr))

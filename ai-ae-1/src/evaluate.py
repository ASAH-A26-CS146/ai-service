from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix)


def evaluate(y_true, y_pred):
    """Mengembalikan empat metrik: accuracy, precision, recall, F1 (macro)."""
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0)
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision_macro': p,
        'recall_macro': r,
        'f1_macro': f1,
    }


def matriks(y_true, y_pred, labels):
    """Tabel label benar vs label tebakan."""
    return confusion_matrix(y_true, y_pred, labels=labels)

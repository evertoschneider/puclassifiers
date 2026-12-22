import random

import numpy as np
import pandas as pd

from sklearn.utils import shuffle
from sklearn.metrics import balanced_accuracy_score, average_precision_score,brier_score_loss, f1_score, matthews_corrcoef, roc_auc_score

class Utils:

    @staticmethod
    def split_pu_data(
        predictors: pd.DataFrame,
        targets: pd.Series,
        records: np.ndarray,
        random_state: int,
        true_labels: pd.Series = None,
        groups: pd.Series = None
    ):
        rng = np.random.default_rng(random_state)

        u = np.where(targets == 0)[0]
        p = np.where(targets == 1)[0]

        rng.shuffle(u)
        rng.shuffle(p)

        true_p, true_u = ((true_labels.iloc[p], true_labels.iloc[u]) if true_labels is not None else (None, None))
        groups_p, groups_u = ((groups.iloc[p], groups.iloc[u]) if groups is not None else (None, None))

        return predictors.iloc[p], targets.iloc[p], records[p], predictors.iloc[u], targets.iloc[u], records[u], true_p, true_u, groups_p, groups_u

    @staticmethod
    def calculate_metrics(predictions: list[float], labels: pd.Series):
        return {
            "Brier": brier_score_loss(labels, predictions),
            "Avg. Precision": average_precision_score(labels, predictions),
            "ROC-AUC": roc_auc_score(labels, predictions),
            "F1 Score": f1_score(labels, np.round(predictions).astype(int), zero_division=0),
            "Matthews Coeff.": matthews_corrcoef(labels, np.round(predictions).astype(int)),
            "Balanced Accuracy": balanced_accuracy_score(labels, np.round(predictions).astype(int))
        }

    def safe_shuffle(*arrays, random_state :int):
        shuffled_valid = iter(shuffle(*[a for a in arrays if a is not None], random_state=random_state))
        return tuple(next(shuffled_valid) if a is not None else None for a in arrays)
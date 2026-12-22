from typing import Dict, Any
from collections import Counter

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, clone
from sklearn import model_selection, compose, pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score, balanced_accuracy_score, accuracy_score, average_precision_score

SCORING = {
    'accuracy': make_scorer(accuracy_score),
    'balanced_accuracy': make_scorer(balanced_accuracy_score),
    'precision': make_scorer(precision_score, pos_label=1, average='binary', zero_division=0),
    'recall': make_scorer(recall_score, pos_label=1, average='binary', zero_division=0),
    'f1': make_scorer(f1_score, pos_label=1, average='binary', zero_division=0),
    'pr_auc': make_scorer(average_precision_score)
}

class ClassificationEstimator(BaseEstimator):

    def __init__(self, classifier: str, seed: int, data_columns: list=None, search_space: Dict[str, Any]=None):

        self.classifier = classifier
        self.data_columns = data_columns
        self.search_space = search_space

        self.seed = seed

    def select_model(self, pos_weight: float=None):

        if self.classifier == "lr":
            model = LogisticRegression(l1_ratio=0.0, class_weight='balanced', random_state=self.seed)
        elif self.classifier == "rf":
            model = RandomForestClassifier(random_state=self.seed, class_weight='balanced')
        else:
            model = XGBClassifier(booster='gbtree', scale_pos_weight=pos_weight, random_state=self.seed, device='gpu', verbosity=0)

        return model

    def get_model(self, targets: pd.Series):

        pos_weight = None
        if self.classifier == 'xgb':
            neg = (targets == 0).sum().item()
            pos = (targets == 1).sum().item()
            pos_weight = neg / pos

        model = self.select_model(pos_weight)

        if self.data_columns is not None:

            steps = [
                ('preprocessor', compose.ColumnTransformer(self.data_columns)),
                ('estimator', model)
            ]

            classifier = pipeline.Pipeline(steps)
        else:
            classifier = model

        return classifier

    def train_model(self, predictors: pd.DataFrame, targets: pd.Series, groups: pd.Series = None):

        classifier = self.get_model(targets)

        kfold_params = {
            "n_splits": 5,
            "shuffle": True,
            "random_state": self.seed
        }

        outer = model_selection.StratifiedKFold(**kfold_params) if groups is None else model_selection.StratifiedGroupKFold(**kfold_params)
        inner = model_selection.StratifiedKFold(**kfold_params) if groups is None else model_selection.StratifiedGroupKFold(**kfold_params)

        oof = np.zeros(len(targets))
        fold_models = []

        for tr_idx, te_idx in outer.split(predictors, targets, groups):

            x_tr, x_te = predictors.iloc[tr_idx], predictors.iloc[te_idx]
            y_tr = targets.iloc[tr_idx]
            g_tr = groups.iloc[tr_idx] if groups is not None else None

            if self.search_space is not None:

                if self.data_columns is None:
                    params = {k.replace('estimator__', ''): v for k, v in self.search_space.items()}
                else:
                    params = self.search_space

                search = model_selection.RandomizedSearchCV(
                    classifier,
                    params,
                    cv=inner,
                    n_iter=30,
                    scoring=SCORING,
                    refit='pr_auc',
                    random_state=self.seed,
                    n_jobs=32
                )

                search.fit(x_tr, y_tr, groups=g_tr)

                prob_model = search.best_estimator_

            else:
                prob_model = clone(classifier).fit(x_tr, y_tr)

            # oof[te_idx] = prob_model.predict_proba(x_te)[:, 1]

            classes = list(prob_model.classes_)

            if 1 in classes:
                oof[te_idx] = prob_model.predict_proba(x_te)[:, classes.index(1)]
            else:
                oof[te_idx] = 0.0

            fold_models.append(prob_model)

        return oof, fold_models

    def find_important_features(self, features: pd.DataFrame, targets: pd.Series, imp_type: str="gain"):

        model = self.get_model(targets)
        est = model.fit(features, targets)

        preprocessor = None
        if isinstance(est, pipeline.Pipeline):
            preprocessor = est['preprocessor']
            est = est['estimator']

        importances = None
        if self.classifier == 'xgb':
            model_score = est.get_booster().get_score(importance_type=imp_type)
            importance_features = Counter(model_score).most_common()

            if preprocessor is None:
                best_feat_idx = np.asarray([list(features.columns).index(f[0]) for f in importance_features])
            else:
                best_feat_idx = np.asarray([int(f[0][1:]) for f in importance_features])

            best_feat_importance = np.asarray([f[1] for f in importance_features])
        else:
            if self.classifier == 'rf':
                importances = est.feature_importances_
            elif self.classifier == "lr":
                importances = np.asarray([abs(iv).item() for iv in est.coef_[0]])

            features_idx = np.asarray([i for i in range(len(importances))])

            pos_best_feat = np.argsort(importances)[::-1]

            best_feat_idx = features_idx[pos_best_feat]
            best_feat_importance = importances[pos_best_feat]

        return best_feat_idx, best_feat_importance, preprocessor
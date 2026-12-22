from typing import Dict, Any

import numpy as np
import pandas as pd

from .utils import Utils

from .classification_estimator import ClassificationEstimator
from .alpha_estimate import PositiveFractionEstimation

class PUSCARClassifier:
    def __init__(self,
        classifier: str='lr',
        seed: int=0,
        data_columns: list=None,
        classifier_params: Dict[str, Any]=None
    ):

        if not isinstance(classifier, str) or classifier not in ['lr', 'rf', 'xgb']:
            raise ValueError('The classifier parameter only accepts the following values: lr, rf, xgb')

        self.classifier = classifier
        self.seed = seed
        self.data_columns = data_columns
        self.classifier_params = classifier_params

        self.weight = None
        self.models = None

        self.alpha = None
        self.c = None

    @staticmethod
    def calculate_c(alpha: float, n_positives: int, n_unlabeled: int):
        return n_positives / (n_positives + (alpha * n_unlabeled))

    def predict_probable_positives(self, probabilities: list[float], weight: float):
        # probabilities = np.clip(probabilities, 1e-6, 1 - 1e-6)

        # odds = (probabilities / (1 - probabilities)) / weight
        # reweighted_probs = odds / (1 + odds)

        # return np.minimum(reweighted_probs / self.c, 1.0)

        calibrated_probs = probabilities / self.c

        return np.array([1.0 if p > 0.5 else 0.0 for p in calibrated_probs])

    def run_ml_and_estimate_alpha(self, predictors: pd.DataFrame, targets: pd.Series, groups: pd.Series=None):

        estimator = ClassificationEstimator(classifier=self.classifier, seed=self.seed, data_columns=self.data_columns, search_space=self.classifier_params)
        predictions, trained_models = estimator.train_model(predictors, targets, groups)

        pfe = PositiveFractionEstimation()
        alpha = pfe.estimate_positive_fraction_in_unlabeled(predictions, targets)

        self.models = trained_models
        self.alpha = alpha

        return predictions, alpha

    def fit_puscar_classifier(self,
        predictors: pd.DataFrame,
        targets: pd.Series,
        records: np.ndarray,
        scar: bool = True,
        true_labels: pd.Series = None,
        groups: pd.Series = None
    ):

        if scar:
            predictors, targets, records, true_labels, groups = Utils.safe_shuffle(predictors, targets, records, true_labels, groups, random_state=self.seed)

        predictions, estimated_alpha = self.run_ml_and_estimate_alpha(predictors=predictors, targets=targets, groups=groups)

        self.c = self.calculate_c(alpha=estimated_alpha, n_positives=targets.value_counts()[1].item(), n_unlabeled=targets.value_counts()[0].item())
        self.weight = (targets == 0).sum() / (targets == 1).sum()

        calibrated_predictions = self.predict_probable_positives(probabilities=predictions, weight=self.weight)

        metrics = None
        if true_labels is not None:
            metrics = Utils.calculate_metrics(predictions=calibrated_predictions, labels=true_labels)

        return estimated_alpha, calibrated_predictions, metrics

    def predict(self, predictors, targets=None):

        # test_probs = np.mean(
        #     [model.predict_proba(predictors)[:, 1] for model in self.models],
        #     axis=0
        # )

        test_probs = np.mean(
            [
                model.predict_proba(predictors)[:, list(model.classes_).index(1)]
                if 1 in model.classes_
                else np.zeros(len(predictors), dtype=float)
                for model in self.models
            ],
            axis=0
        )

        predictions = self.predict_probable_positives(test_probs, self.weight)

        if targets is not None:
            return Utils.calculate_metrics(predictions, targets)
        else:
            return predictions
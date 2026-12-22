import numpy as np
import pandas as pd

from typing import Dict, Any
from collections import defaultdict

from sklearn.pipeline import Pipeline

from .utils import Utils

from .classification_estimator import ClassificationEstimator
from .clustering_estimator import ClusteringEstimator

from .puscar import PUSCARClassifier

class PUSNARClassifier:

    def __init__(self,
        cluster: str='gmm',
        classifier: str='lr',
        seed: int=0,
        max_clusters: int=5,
        select_top_half: bool=False,
        data_columns: list=None,
        classifier_params: Dict[str, Any]=None,
        cluster_params: Dict[str, Any]=None
    ):

        if not isinstance(cluster, str) or cluster not in ['gmm', 'nmf']:
            raise ValueError('The cluster parameter only accepts the following values: gmm, nmf')

        if not isinstance(classifier, str) or classifier not in ['lr', 'rf', 'xgb']:
            raise ValueError('The classifier parameter only accepts the following values: lr, rf, xgb')

        self.cluster = cluster
        self.classifier = classifier
        self.seed = seed

        self.max_clusters = max_clusters
        self.select_top_half = select_top_half

        self.data_columns = data_columns
        self.classifier_params = classifier_params
        self.cluster_params = cluster_params

        self.preprocessor_ = None
        self.feature_idx_ = None
        self.cluster_models_ = []

    @staticmethod
    def compute_posterior_probabilities(predictions_dict: dict, targets_dict: dict, true_labels_dict: dict):

        probability = []
        target = []
        true_label = []
        record = []

        for key, value in targets_dict.items():
            record.append(key)

            target.append(np.mean(value).astype(int))
            true_label.append(np.mean(true_labels_dict[key]).astype(int))

            if len(value) > 1:
                psx = 1 - np.prod(1 - np.asarray(predictions_dict[key]))
            else:
                psx = np.mean(predictions_dict[key])

            probability.append(psx)

        return np.asarray(probability), np.asarray(target), np.asarray(true_label), np.asarray(record)

    def get_clusters(self, predictors, importances: Dict[int, float], preprocessor: Pipeline=None):
        estimator = ClusteringEstimator(cluster=self.cluster, seed=self.seed, cluster_params=self.cluster_params)

        f_idx, f_importance = list(map(np.array, zip(*importances.items())))

        n_clusters = estimator.find_cluster_count(
            data=predictors,
            feature_idx=f_idx,
            importance_values=f_importance,
            max_clusters=self.max_clusters,
            select_top_half=self.select_top_half,
            preprocessor=preprocessor
        )

        cluster_idx, sel_idx = estimator.divide_positives_into_clusters(
            data=predictors,
            feature_idx=f_idx,
            importance_values=f_importance,
            n_clusters=n_clusters,
            select_top_half=self.select_top_half,
            preprocessor=preprocessor
        )

        return cluster_idx, sel_idx

    def get_model_importances(self, predictors: pd.DataFrame, targets: pd.Series):

        estimator = ClassificationEstimator(classifier=self.classifier, seed=self.seed, data_columns=self.data_columns)

        feature_records, importance_values, preprocessor = estimator.find_important_features(features=predictors, targets=targets)
        importances = dict(zip(feature_records, importance_values))

        return importances, preprocessor

    def fit_pusnar_classifier(self,
       predictors: pd.DataFrame,
       targets: pd.Series,
       records: np.ndarray,
       true_labels: pd.Series = None,
       groups: pd.Series = None
    ):

        predictors, targets, records, true_labels, groups = Utils.safe_shuffle(predictors, targets, records, true_labels, groups, random_state=self.seed)

        importances, preprocessor = self.get_model_importances(predictors, targets)

        preds_p, targets_p, recs_p, preds_u, targets_u, recs_u, true_labels_p, true_labels_u, groups_p, groups_u = Utils.split_pu_data(predictors, targets, records, self.seed, true_labels, groups)

        cluster_idx, feature_idx = self.get_clusters(preds_p, importances, preprocessor)

        if preprocessor is not None:
            preds_p = preprocessor.transform(preds_p)
            preds_u = preprocessor.transform(preds_u)

            self.preprocessor_ = preprocessor

        self.feature_idx_ = feature_idx

        if isinstance(preds_p, pd.DataFrame):
            preds_p = preds_p.to_numpy()
            preds_u = preds_u.to_numpy()

        preds_p, preds_u = preds_p[:, feature_idx], preds_u[:, feature_idx]

        alpha_list = []

        rec_predictions = defaultdict(list)
        rec_targets = defaultdict(list)
        rec_true_labels = defaultdict(list)

        for i, idx in enumerate(cluster_idx):

            if len(idx) < 10:
                print(f"Cluster with only {len(idx)} samples")
                continue

            preds_cluster = pd.DataFrame(np.vstack([preds_p[idx], preds_u]), columns =self.feature_idx_)
            targets_cluster = pd.Series(np.concatenate([targets_p.iloc[idx], targets_u]))

            recs_cluster = np.concatenate([recs_p[idx], recs_u])
            true_labels_cluster = np.concatenate([true_labels_p.iloc[idx], true_labels_u])

            groups_cluster = pd.Series(np.concatenate([groups_p.iloc[idx], groups_u]))

            preds_cluster, targets_cluster, recs_cluster, true_labels_cluster, groups_cluster = Utils.safe_shuffle(
                preds_cluster,
                targets_cluster,
                recs_cluster,
                true_labels_cluster,
                groups_cluster,
                random_state=self.seed
            )

            scar_model = PUSCARClassifier(classifier=self.classifier, seed=self.seed, classifier_params=self.classifier_params)
            cluster_alpha, predictions, metrics = scar_model.fit_puscar_classifier(
                predictors=preds_cluster,
                targets=targets_cluster,
                records=recs_cluster,
                scar=False,
                true_labels=None,
                groups=groups_cluster
            )

            self.cluster_models_.append(scar_model)

            alpha_list.append(cluster_alpha)

            for j, r in enumerate(recs_cluster):
                rec_predictions[r].append(predictions[j])
                rec_targets[r].append(targets_cluster[j])
                rec_true_labels[r].append(true_labels_cluster[j])

        estimated_alpha = sum(alpha_list)

        probabilities, targets, true_labels, records = self.compute_posterior_probabilities(
            predictions_dict=rec_predictions,
            targets_dict=rec_targets,
            true_labels_dict=rec_true_labels
        )

        metrics = None
        if true_labels is not None:
            metrics = Utils.calculate_metrics(probabilities, pd.Series(true_labels))

        return estimated_alpha, len(cluster_idx), metrics

    def predict(self, predictors, targets=None):
        data = self.preprocessor_.transform(predictors) if self.preprocessor_ else predictors

        if isinstance(data, pd.DataFrame):
            data = data.iloc[:, self.feature_idx_]

            data = data.set_axis(self.feature_idx_, axis=1)
        else:
            data = data[:, self.feature_idx_]

        cluster_preds = np.array([scar_model.predict(data) for scar_model in self.cluster_models_])

        # (união de eventos independentes: 1 - prod(1 - p_k)):
        final_probabilities = 1.0 - np.prod(1.0 - cluster_preds, axis=0)

        if targets is not None:
            return Utils.calculate_metrics(final_probabilities, targets)

        return final_probabilities
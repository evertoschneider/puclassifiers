
from typing import Dict, Any

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator

from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler

from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV

from sklearn.decomposition import NMF
from sklearn.mixture import GaussianMixture


class ClusteringEstimator(BaseEstimator):

    def __init__(self, cluster: str, seed: int, cluster_params: Dict[str, Any]=None):

        self.cluster = cluster
        self.cluster_params = cluster_params
        self.seed = seed

    @staticmethod
    def preprocess_data(data: pd.DataFrame, feature_idx: np.ndarray, importance_values: np.ndarray, select_top_half: bool):

        if isinstance(data, pd.DataFrame):
            data = data.to_numpy()

        if select_top_half:
            half = int(len(feature_idx) / 2)
            idx = feature_idx[:half]
            importance_score = importance_values[:half]
        else:
            idx = feature_idx
            importance_score = importance_values

        scaled_features = data[:, idx] * importance_score

        return scaled_features, idx

    def find_cluster_count(self,
        data: pd.DataFrame,
        feature_idx: np.ndarray,
        importance_values: np.ndarray,
        max_clusters: int,
        select_top_half: bool,
        preprocessor: Pipeline=None
    ):

        if preprocessor is not None:
            data = preprocessor.transform(data)

        data, sel_idx = self.preprocess_data(data=data, feature_idx=feature_idx, importance_values=importance_values, select_top_half=select_top_half)

        best_n = 2
        best_score = -1

        for n_clusters in range(2, max_clusters + 1):
            labels = None
            if self.cluster == 'gmm':
                model = GaussianMixture(n_components=n_clusters, random_state=self.seed)
                labels = model.fit_predict(data)
            elif self.cluster == 'nmf':
                model = NMF(n_components=n_clusters, random_state=self.seed)
                w = model.fit_transform(data)
                labels = np.argmax(w, axis=1)

            if len(set(labels)) > 1:
                score = silhouette_score(data, labels)

                if score > best_score:
                    best_score = score
                    best_n = n_clusters

        return best_n

    @staticmethod
    def scorer(estimator, predictors, max_noise=0.3):

        if hasattr(estimator, 'predict'):
            labels = estimator.predict(predictors)
        else:
            w = estimator.transform(predictors)
            labels = np.argmax(w, axis=1)

        mask = labels != -1

        n_clusters = len(set(labels[mask]))
        noise_frac = 1 - mask.mean()

        if n_clusters < 2 or noise_frac > max_noise:
            return -np.inf

        sil = silhouette_score(predictors[mask], labels[mask])

        # temp_return = sil * (1 - noise_frac)

        return sil * (1 - noise_frac)

    def divide_positives_into_clusters(self,
        data: pd.DataFrame,
        feature_idx: np.ndarray,
        importance_values: np.ndarray,
        n_clusters: int,
        select_top_half: bool,
        preprocessor: Pipeline=None
    ):

        if preprocessor is not None:
            data = preprocessor.transform(data)

        data, sel_idx = self.preprocess_data(data=data, feature_idx=feature_idx, importance_values=importance_values, select_top_half=select_top_half)

        scaler = MinMaxScaler()
        data = scaler.fit_transform(data)

        cluster_config = {
            'gmm': (GaussianMixture, 'fit_predict'),
            'nmf': (NMF, 'fit_transform')
        }

        model_class, prediction_method_name = cluster_config[self.cluster]
        model = model_class(n_components=n_clusters, random_state=self.seed)

        if self.cluster_params is not None:

            if 'n_components' in self.cluster_params:
                del self.cluster_params['n_components']

            search = RandomizedSearchCV(
                estimator=model,
                param_distributions=self.cluster_params,
                n_iter=25,
                scoring=self.scorer,
                cv=[(np.arange(len(data)), np.arange(len(data)))],
                n_jobs=6,
                random_state=self.seed
            )

            search.fit(data)

            fitted_model = search.best_estimator_
        else:
            fitted_model = model.fit(data)

        if hasattr(fitted_model, 'predict'):
            labels = fitted_model.predict(data)
        else:
            w = fitted_model.transform(data)
            labels = np.argmax(w, axis=1)

        cluster_idx = []
        for v in np.unique(labels):
            idx = list(np.where(labels == v)[0])
            cluster_idx.append(idx)

        return cluster_idx, sel_idx
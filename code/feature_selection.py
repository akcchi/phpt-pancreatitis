# Feature selection transformers for sklearn pipelines
# FILTER METHODS
# Relief: uses skrebate's ReliefF
# Mutual information: uses sklearn's mutual_info_classif
# Correlation-based: implementation of Hall (1999)
#   https://ml.cms.waikato.ac.nz/publications/1999/99MH-Thesis.pdf


import heapq
from math import sqrt

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif
from skrebate import ReliefF

from utils import RANDOM_CONST


def relief_selector(X, y):
    """
    Relief feature selection
    Parameters:
        X (DataFrame): input
        y (Series): target labels
    Returns:
        tuple (list, ndarray):
        - selected feature names (list)
        - selected features' importances (ndarray)
    """
    all_features = list(X.columns)

    selector = ReliefF(n_neighbors=20, discrete_threshold=2, n_jobs=2)

    intermediate = X.copy()
    intermediate.insert(0, "pancreatitis", y)
    intermediate = intermediate.dropna()  # should not be any if imputed
    intermediate = intermediate.apply(pd.to_numeric)

    selector.fit(
        intermediate[all_features].to_numpy(), intermediate["pancreatitis"].to_numpy()
    )
    del intermediate

    fi_dict = {}
    for feature_name, feature_score in zip(all_features, selector.feature_importances_):
        fi_dict.update({feature_name: feature_score})
    del selector

    fi = pd.Series(fi_dict)
    fi = fi[fi > 0.1]
    return list(fi.index), fi.to_numpy()


def mi_selector(X, y):
    """
    Mutual information feature selection
    Parameters:
        X (DataFrame): input
        y (Series): target labels
    Returns:
        tuple (list, ndarray):
        - selected feature names (list)
        - selected features' importances (ndarray)
    """

    mi_arr = mutual_info_classif(
        X, y, discrete_features="auto", random_state=RANDOM_CONST
    )

    mi = pd.Series(mi_arr, index=list(X.columns))
    mi = mi[mi >= 0.015]
    return list(mi.index), mi.to_numpy()


def cfs_selector(X, y):
    """
    Correlation-based feature selection
    Parameters:
        X (DataFrame): input
        y (Series): target labels
    Returns:
        tuple (list, float):
            - best_subset (list)
            - best_merit (float)
    """

    intermediate = X.copy()
    intermediate.insert(0, "pancreatitis", y)

    corr_matrix = intermediate.corr()
    target_corr_matrix = corr_matrix["pancreatitis"].sort_values(ascending=False)
    del corr_matrix

    # Nested functions oof
    def get_merit(subset):
        """
        Parameters:
            subset (list): list of feature names in subset
        Returns:
            merit (float): merit of subset (see Hall 1999)
        """
        k = len(subset)

        # Average class-feature correlation
        class_feature_corr = []
        for feature in subset:
            class_feature_corr.append(abs(target_corr_matrix[feature]))
        avg_cf = np.mean(class_feature_corr)

        # Average feature-feature correlation
        feature_feature_corr = intermediate[subset].corr()
        feature_feature_corr.values[
            np.tril_indices_from(feature_feature_corr.values)
        ] = np.nan
        feature_feature_corr = abs(feature_feature_corr)
        avg_ff = feature_feature_corr.unstack().mean()

        return (k * avg_cf) / sqrt(k + (k * (k - 1) * avg_ff))

    def cfs_best_first(feature_names, get_merit, max_stale=5):
        """
        Best-first search for correlation-based feature selection

        Parameters:
            feature_names (list[str]): all candidate features
            get_merit (callable): function that takes a list of feature names and returns merit
            max_stale (int): stop if this many expansions without improvement

        Returns:
            tuple (list, float): best_subset, best_merit
        """
        # Priority queue for best-first (negative merit because heapq is min-heap)
        open_list = []

        # Starting subset with one feature
        start_merit = -1
        start = [None]
        for feature in feature_names:
            abs_coeff = abs(target_corr_matrix[feature])
            if abs_coeff > start_merit:
                start_merit = abs_coeff
                start[0] = feature

        heapq.heappush(open_list, (-start_merit, start))

        best_subset = start
        best_merit = start_merit

        stale_count = 0
        visited = set()

        while open_list and stale_count < max_stale:
            # Get the current best subset
            _, subset = heapq.heappop(open_list)

            # Try expanding by adding one unused feature
            for f in feature_names:
                if f not in subset:
                    new_subset = tuple(sorted(subset + [f]))
                    if new_subset in visited:
                        continue
                    visited.add(new_subset)

                    merit = get_merit(list(new_subset))
                    heapq.heappush(open_list, (-merit, list(new_subset)))

                    # Update best found
                    if merit > best_merit:
                        best_merit = merit
                        best_subset = list(new_subset)
                        stale_count = 0  # Reset because improved

            # If no improvement, increment stale counter
            stale_count += 1

        return best_subset, best_merit

    feature_names = list(X.columns)
    best_subset, best_merit = cfs_best_first(feature_names, get_merit, max_stale=10)

    return best_subset, best_merit


class ReliefSelector(TransformerMixin, BaseEstimator):
    """
    Feature selection using ReliefF
    """

    def __init__(self):
        self._selector = relief_selector
        self.selected_features = None
        self.selected_features_importances = None

    def fit(self, X, y):
        # Get list of selected features
        self.selected_features, self.selected_features_importances = self._selector(
            X, y
        )
        return self

    def transform(self, X):
        # Return X with selected features ONLY
        if self.selected_features is None:
            raise RuntimeError("Transformer not yet fitted")

        return X[self.selected_features]


class MutualInfoSelector(TransformerMixin, BaseEstimator):
    """
    Mutual info feature selection
    """

    def __init__(self):
        self._selector = mi_selector
        self.selected_features = None
        self.selected_features_importances = None

    def fit(self, X, y):
        # Get list of selected features
        self.selected_features, self.selected_features_importances = self._selector(
            X, y
        )
        return self

    def transform(self, X):
        # Return X with selected features ONLY
        if self.selected_features is None:
            raise RuntimeError("Transformer not yet fitted")

        return X[self.selected_features]


class CFSSelector(TransformerMixin, BaseEstimator):
    """
    Correlation-based feature selection
    """

    def __init__(self):
        self._selector = cfs_selector
        self.selected_features = None
        self.selected_features_merit = None

    def fit(self, X, y):
        # Get list of selected features
        self.selected_features, self.selected_features_merit = self._selector(X, y)
        return self

    def transform(self, X):
        # Return X with selected features ONLY
        if self.selected_features is None:
            raise RuntimeError("Transformer not yet fitted")

        return X[self.selected_features]

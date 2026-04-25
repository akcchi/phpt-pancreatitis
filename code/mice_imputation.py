# Wrapper for miceforest (github.com/AnotherSamWilson/miceforest)
# Imputer for use in sklearn pipelines

import miceforest as mf
from sklearn.base import BaseEstimator, TransformerMixin

from utils import RANDOM_CONST


class MiceImputeTransformer(TransformerMixin, BaseEstimator):
    def __init__(self, n_jobs):
        self.kernel = None
        self.n_jobs = n_jobs

    def fit(self, X, y=None):
        # Here X is the training data for CURRENT FOLD
        self.kernel = mf.ImputationKernel(
            data=X.reset_index(drop=True, inplace=False),
            variable_schema=X.columns.to_list(),
            mean_match_candidates=5,
            mean_match_strategy="fast",
            random_state=RANDOM_CONST,
        )

        self.kernel.mice(
            iterations=5, boosting="rf", n_estimators=10, num_threads=self.n_jobs
        )
        return self

    def fit_transform(self, X, y=None):
        self.fit(X)
        return self.kernel.complete_data()

    def transform(self, X):
        return (
            self.kernel.impute_new_data(
                new_data=X.reset_index(drop=True, inplace=False),
                random_state=RANDOM_CONST,
            )
        ).complete_data()

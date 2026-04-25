# Adapter for imbalanced-learn's SMOTE resamplers
# Different SMOTE resampling needed depending on feature types:
# - Numerical/categorical: SMOTENC
# - Numerical only: SMOTE
# - Categorical only: SMOTEN
# Need to use correct SMOTE after feature selection
# Cannot externally set beforehand since selection is specific to training data


from imblearn.over_sampling import SMOTE, SMOTEN, SMOTENC

from utils import load_fresh_helper_list, RANDOM_CONST


all_numerical_names = load_fresh_helper_list("all_numerical_features")
all_categorical_names = load_fresh_helper_list("all_categorical_features")


class SmoteAdapter:
    """MUST ONLY USE WITH imbalanced-learn's Pipeline"""

    def __init__(self):
        self.smoter = None

    def fit(self, X, y):
        """DO NOT USE: should use `fit_resample` in all cases.
        Returns:
            self (object): Return the instance itself
        """
        return self

    def fit_resample(self, X, y):
        numerical_count = 0
        categorical_names = list()

        all_features = list(X.columns)

        for feature in all_features:
            name = feature.rsplit("__", 1)[-1]
            if name in all_numerical_names:
                numerical_count += 1
            elif name in all_categorical_names:
                categorical_names.append(feature)
            else:
                raise Exception("Unknown feature???")

        if (numerical_count + len(categorical_names)) != len(all_features):
            raise Exception("Counting categorical features went wrong")

        if numerical_count == 0:  # categorical features only
            self.smoter = SMOTEN(random_state=RANDOM_CONST)
        elif len(categorical_names) == 0:  # numerical features only
            self.smoter = SMOTE(random_state=RANDOM_CONST)
        else:  # mixed categorical and numerical features
            self.smoter = SMOTENC(
                categorical_features=categorical_names, random_state=RANDOM_CONST
            )

        return self.smoter.fit_resample(X=X, y=y)
        # resample = self.smoter.fit_resample(X=X, y=y)
        # return (resample[0], resample[1])

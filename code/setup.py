# Setup for nested CV procedure and model configurations (hyperparameters etc)

import numpy as np
from scipy.stats import loguniform, uniform
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import QuantileTransformer
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.model_selection import cross_validate, RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    make_scorer,
    average_precision_score,
    fbeta_score,
    f1_score,
    recall_score,
    precision_score,
    balanced_accuracy_score,
    accuracy_score,
    roc_auc_score,
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImblearnPipeline
from xgboost import XGBClassifier

from utils import load_fresh_helper_list, RANDOM_CONST
from mice_imputation import MiceImputeTransformer
from feature_selection import CFSSelector, MutualInfoSelector, ReliefSelector
from smote_adapter import SmoteAdapter


numerical_features_indices = load_fresh_helper_list("numerical_idx")
categorical_features_indices = load_fresh_helper_list("categorical_idx")


def get_model_config(name, weights=False, y_ratio=None, balanced_rf=False):
    """
    Get sklearn classifier object and hyperparameter grid

    Parameters:
        name (str): name of classification algorithm
            - "lr": logistic regression
            - "svm": support vector machine
            - "dt": decision tree
            - "gbdt": XGBoost
            - "rf": random forest
        weights (bool):
            - False: (default)
            - True: apply balanced class weights
        y_ratio (float): optional. For GBDT ONLY
        balanced_rf (bool):
            - False: (default)
            - True: use balanced random forest (resample per bootstrap)
    Returns:
        tuple (Object, dict): classifier and hyperparameter grid
    """

    if name not in ["lr", "svm", "dt", "gbdt", "rf"]:
        raise Exception("Invalid model name")

    if name == "gbdt" and weights and y_ratio == None:
        raise Exception("Need y ratio for GBDT weights")

    match name:
        case "lr":
            classifier = LogisticRegression(
                class_weight="balanced" if weights else None,
                random_state=RANDOM_CONST,
                solver="liblinear",
                max_iter=150,
            )

            hyperparameters = {"classifier__C": loguniform(1e-2, 1e2)}

        case "svm":
            classifier = SVC(
                kernel="rbf",
                cache_size=2000,
                class_weight="balanced" if weights else None,
                random_state=RANDOM_CONST,
            )

            hyperparameters = {
                "classifier__C": loguniform(1e-3, 1e3),
                "classifier__gamma": loguniform(1e-3, 1e3),
            }

        case "dt":
            classifier = DecisionTreeClassifier(
                random_state=RANDOM_CONST, class_weight="balanced" if weights else None
            )

            hyperparameters = {
                "classifier__max_depth": [3, 4, 5, 6, 7, None],
                "classifier__min_samples_leaf": [1, 2, 3, 4, 5],
                "classifier__max_features": ["sqrt", 0.5, None],
                "classifier__ccp_alpha": uniform(loc=0.0, scale=0.02),  # 0.0-0.02
            }

        case "gbdt":
            # Class weights added later in nested CV procedure as y dimensions needed
            classifier = XGBClassifier(
                n_estimators=200,
                learning_rate=0.2,
                objective="binary:logistic",
                n_jobs=2,
                random_state=RANDOM_CONST,
                enable_categorical=True,
                scale_pos_weight=y_ratio if weights else 1,
            )

            hyperparameters = {
                "classifier__max_depth": [3, 4, 5, 6, 7],
                "classifier__min_child_weight": [1, 2, 3, 4, 5],
                "classifier__subsample": [0.7, 0.8, 0.9, 1.0],  # samples
                "classifier__colsample_bytree": [0.7, 0.8, 0.9, 1.0],  # features
                "classifier__max_delta_step": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            }

        case "rf":
            if weights:
                classifier = RandomForestClassifier(
                    n_estimators=100,
                    bootstrap=True,
                    n_jobs=2,
                    random_state=RANDOM_CONST,
                    class_weight="balanced_subsample",
                )
            elif balanced_rf:  # resample during bootstrap
                classifier = BalancedRandomForestClassifier(
                    n_estimators=100, n_jobs=2, random_state=RANDOM_CONST
                )
            else:
                classifier = RandomForestClassifier(
                    n_estimators=100,
                    bootstrap=True,
                    n_jobs=2,
                    random_state=RANDOM_CONST,
                    class_weight=None,
                )

            hyperparameters = {
                "classifier__max_depth": [3, 4, 5, 6, 7, None],
                "classifier__min_samples_leaf": [1, 2, 3, 4, 5],
                "classifier__max_features": ["sqrt", 0.5, None],
            }

    return classifier, hyperparameters


def perform_nested_cv(X, y, selection, oversampling, model):
    """
    Do nested cross validation
    Parameters:
        X (DataFrame): input dataset. MUST be numerical THEN categorical features
        y (DataFrame): target labels
        selection (str): feature selection method, one of
            - "none"
            - "cfs"
            - "mi"
            - "relief"
            - "sbs"
        oversampling (str): oversampling method, one of
            - "none": balanced class weights
            - "random": random oversampling
            - "smote": SMOTE oversampling
        model (str): name of classification algorithm
            - "lr": logistic regression
            - "svm": support vector machine
            - "dt": decision tree
            - "gbdt": XGBoost
            - "rf": random forest

    Returns:
        scores (dict): dict of scores INCLUDING fitted estimators at each outer loop
    """

    if selection not in ["none", "cfs", "mi", "relief", "sbs"]:
        raise Exception("Specify feature selection")

    if oversampling not in ["none", "random", "smote"]:
        raise Exception("Specify if oversampling")

    if model not in ["lr", "svm", "dt", "gbdt", "rf"]:
        raise Exception("Specify model")

    # Get classifier and hyperparameter dict
    if oversampling == "none":  # use class weights balancing instead
        classifier, hyperparameter_grid = get_model_config(
            name=model,
            weights=True,
            y_ratio=(
                (float(np.sum(y.array == 0)) / np.sum(y.array == 1))
                if model == "gbdt"
                else None
            ),
        )
    elif oversampling == "random":
        classifier, hyperparameter_grid = get_model_config(
            name=model, weights=False, balanced_rf=True
        )
    else:
        classifier, hyperparameter_grid = get_model_config(name=model, weights=False)

    quantile_transformer = QuantileTransformer(
        output_distribution="normal", subsample=None, random_state=RANDOM_CONST
    )

    scaler = ColumnTransformer(
        transformers=[
            (
                "scale_continuous_features",
                quantile_transformer,
                numerical_features_indices,
            ),
            ("pass_binary_features", "passthrough", categorical_features_indices),
        ]
    ).set_output(transform="pandas")

    steps = [
        ("mice_imputation", MiceImputeTransformer(2)),
        ("scale_continuous", scaler),
        ("classifier", classifier),
    ]

    # Feature selection
    if selection != "none":
        match selection:
            case "cfs":
                feature_selector = CFSSelector()
            case "mi":
                feature_selector = MutualInfoSelector()
            case "relief":
                feature_selector = ReliefSelector()
            case "sbs":
                feature_selector = SequentialFeatureSelector(
                    estimator=classifier,
                    n_features_to_select="auto",
                    tol=-0.01,
                    direction="backward",
                    scoring="average_precision",
                    cv=2,
                    n_jobs=1,
                ).set_output(transform="pandas")
        steps.insert((len(steps) - 1), ("feature_selection", feature_selector))

    # Imbalance strategy (class weights OR random oversampling OR SMOTE)
    if oversampling == "none":
        pipe = Pipeline(steps=steps)
    elif oversampling == "random":
        # NOTE: RF + random oversampling uses BalancedRandomForestClassifier's
        # default bootstrap resampling; no need for separate oversampler
        if model != "rf":
            steps.insert(
                (len(steps) - 1),
                ("random_oversampling", RandomOverSampler(random_state=RANDOM_CONST)),
            )
        pipe = ImblearnPipeline(steps=steps)
    elif oversampling == "smote":
        steps.insert(
            (len(steps) - 1),
            ("smote_oversampling", SmoteAdapter()),
        )
        pipe = ImblearnPipeline(steps=steps)

    # Nested CV inner loop (randomised search)
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=hyperparameter_grid,
        n_iter=60,
        scoring="average_precision",
        n_jobs=4,
        refit=True,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_CONST),
        verbose=1,
        random_state=RANDOM_CONST,
    )

    scoring = {
        "auprc": make_scorer(average_precision_score),
        "f2": make_scorer(fbeta_score, beta=2),
        "f1": make_scorer(f1_score),
        "recall": make_scorer(recall_score),
        "precision": make_scorer(precision_score),
        "bacc": make_scorer(balanced_accuracy_score),
        "accuracy": make_scorer(accuracy_score),
        "auroc": make_scorer(roc_auc_score),
    }

    # Nested CV outer loop
    scores = cross_validate(
        estimator=search,
        X=X,
        y=y,
        scoring=scoring,
        cv=StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_CONST),
        n_jobs=1,
        return_estimator=True,  # NOTE: fitted models
        return_indices=True,  # NOTE: train/test indices
    )

    return scores

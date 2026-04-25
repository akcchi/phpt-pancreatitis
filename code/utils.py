# Helper functions

import json
import pandas as pd


RANDOM_CONST = 99


def load_fresh_helper_list(name):
    """
    Load in previously saved helper list.
    Refers to features in X (INPUT) dataset
    NOTE: does not include "pancreatitis" (target feature)

    Parameters:
        name (str): name of helper list; one of:
            - all_numerical_features (len=13)
            - all_categorical_features (len=38)
            - numerical_idx (len=13; 0 to 12; NOTE assumes numerical+categorical)
            - categorical_idx (len=38; 13 to 50; NOTE assumes numerical+categorical)

    Returns:
        list (list): helper list
    """

    # NOTE: change filepaths
    helper_filepaths = {
        "all_numerical_features": "../files/helpers/all_numerical_features.json",
        "all_categorical_features": "../files/helpers/all_categorical_features.json",
        "numerical_idx": None,
        "categorical_idx": None,
    }

    if name not in helper_filepaths.keys():
        raise Exception("Invalid name")

    if "idx" in name:
        match name:
            case "numerical_idx":
                helper_list = list(range(0, 13))  # 0 to 12
            case "categorical_idx":
                helper_list = list(range(13, 51))  # 13 to 50
    else:
        with open(helper_filepaths[name], "r") as f:
            helper_list = json.load(f)

    return helper_list


def get_fresh_helper_dataframe(name):
    """
    Create a helper dataframe to help keep track of INPUT features: type, indices
    NOTE: does not include "pancreatitis" (target feature)

    Parameters:
        name (str): which selection of features:
            - all (13 num + 38 cat = 51 total)

    Returns:
        df (DataFrame): helper dataframe. Grouped by NUMERICAL then CATEGORICAL.
    """

    match name:
        case "all":
            numerical_features = load_fresh_helper_list("all_numerical_features")
            categorical_features = load_fresh_helper_list("all_categorical_features")
        case _:
            raise Exception("Invalid argument")

    numerical_type = ["num"] * len(numerical_features)
    categorical_type = ["cat"] * len(categorical_features)

    df = pd.DataFrame(
        {
            "type": numerical_type + categorical_type,
            "name": numerical_features + categorical_features,
        }
    )

    # NOTE
    # Create helper dataframe with num+cat names
    # When dropping feature, drop row by feature name and reset index
    # Derive new helper list from dataframe's columns
    return df


def drop_feature_from_df(feature, df):
    """
    Drop feature from helper dataframe, updating indices

    Parameters:
        feature (str): name of feature to drop
        df (DataFrame): helper dataframe to update

    Returns:
        filter_df (DataFrame): updated dataframe
    """

    if feature not in df["name"].values.tolist():
        raise Exception("Feature not found in helper dataframe...")

    filter = df["name"].str.contains(feature)
    filter_df = df[~filter]
    return filter_df.reset_index(drop=True)


def get_helper_list_from_df(name, df):
    """
    Get helper list from helper dataframe, for use in feature elimination.
    Parameters:
        name (str): name of helper list; one of:
            - categorical_features (names)
            - numerical_features (names)
            - categorical_features_indices (indices)
            - numerical_features_indices (indices)
        df (DataFrame): helper dataframe
    Returns:
        list (list): helper list
    """

    match name:
        case "categorical_features":
            list = df.loc[df["type"] == "cat", "name"].tolist()
        case "numerical_features":
            list = df.loc[df["type"] == "num", "name"].tolist()
        case "categorical_features_indices":
            list = df.index[df["type"] == "cat"].tolist()
        case "numerical_features_indices":
            list = df.index[df["type"] == "num"].tolist()
        case _:
            raise Exception("Invalid name")

    # LENGTH: len(df.index)
    # print(len(df.columns))
    return list

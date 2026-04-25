## Contents
- Jupyter notebooks: if running in-place create new directories under `../outputs`
	- `1.*` running the nested CV procedure
	- `2.*` analysing and visualising model performances
	- `3.*` analysing and visualising feature importances
- Scripts, mainly:
	- `setup.py`: setup for nested CV framework and configuration options
	- `feature_selection.py`: sklearn-compatible transformers for feature selection
	- `mice_imputation.py`: wrapper for [`miceforest`](https://github.com/AnotherSamWilson/miceforest) for MICE imputation
	- `smote_adapter.py`: adapter for [`imbalanced-learn`](https://github.com/scikit-learn-contrib/imbalanced-learn)'s SMOTE resamplers
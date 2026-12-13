__Evaluating supervised learning methods for pancreatitis identification in primary hyperparathyroidism patients using patient registry data__

Code repository for the nested cross-validation (CV) framework used and data visualisations. The nested CV procedure is summarised in the diagram below.

---
![Diagram showing nested cross-validation procedure](/nested_cv_diagram.jpg)\
__Figure:__ Nested CV procedure to estimate performance of model building (fitting and hyperparameter tuning) pipeline. At each training fold of the outer loop, a complete model building pipeline including cross-validated grid search is carried out. The refit model is evaluated on the unseen outer test fold. The process is repeated for an unbiased cross-validated performance estimate of a model obtained from this model building pipeline.

---

## Dependencies
Recreate the conda environment using `environment.yml` i.e. by running
```
conda env create -f environment.yml
```
Activate the environment (`conda activate phpt`), then install additional Python packages using `requirements.txt` i.e. by running
```
pip install -r requirements.txt
```
Refer to [conda docs](https://docs.conda.io/projects/conda/en/25.3.x/user-guide/tasks/manage-environments.html#creating-an-environment-from-an-environment-yml-file) for more info.

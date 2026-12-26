# California housing | Ordinary least squares

Predict block-group median house value from housing and location features using NumPy least squares. This is an educational regression benchmark on [the included CSV](data/raw/housing.csv). The held-out rows come from the same historical dataset. This study does not establish performance in new locations or current prices.

## Reproduce from the repository root

Use a clean Python 3.11 environment for the repository requirements.

~~~sh
python -m pip install -r requirements.txt -r requirements-notebook.txt
python -m unittest test_ols
python train.py
python report.py
streamlit run app.py
~~~

[Corrected notebook](notebooks/corrected_ols.ipynb) · [Numbers, data checksum, versions and coefficients](outputs/corrected/metrics.json)

## Evaluation correction

Split the 20,640 rows first (80/20, seed 42). Learn the bedroom median, ocean category vocabulary, reference category, mean and scale on the 16,512 training rows. Unknown categories use the reference encoding and are counted. There were none in this test. Add an intercept and use numpy.linalg.lstsq, which avoids forming and inverting X transpose X. Tests include a rank-deficient design and predictions from an independent scikit-learn fit.

| Same split | Train RMSE | Train R² | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| Historical preprocessing | 68,433.94 | 0.649665 | 70,060.52 | 0.625424 |
| Training-only preprocessing | 68,433.94 | 0.649665 | 70,059.19 | 0.625438 |

All 207 missing bedroom values happened to be in the 4,128 test rows. The full-data median was 435, the training median 437. The small metric difference is secondary to removing test information. These updated results use the versions in the JSON. The pinned app environment and Streamlit UI require separate validation.

![Observed, predicted and residual values for held-out rows](outputs/corrected/diagnostics.png)

Targets pile up at the upper bound. Large residuals and predictions outside the plausible range limit practical use. The Streamlit demo now uses the same feature transform and the new local models/ols_v2.pkl cache. Only use locally generated model files.

The previous notebook, outputs/plots and outputs/results/model_coefficients.npy are preserved historical artifacts. Do not use those outputs as results of the corrected fit.

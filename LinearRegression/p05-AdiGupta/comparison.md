# Agreement Table — MyLinearRegression vs scikit-learn

All numbers are the **actual maximum absolute differences** observed on the test suite
(`python3 test_linreg.py`).  Tolerances follow the project brief.

| Comparison                              | max\|Δ\|     | Tolerance | Pass |
|-----------------------------------------|-------------|-----------|------|
| OLS coef  (make_reg n=200 p=5)          | 0.00e+00    | 1e-10     | yes  |
| OLS intercept (same)                    | 0.00e+00    | 1e-10     | yes  |
| OLS coef  (make_reg n=50 p=40)          | 0.00e+00    | 1e-10     | yes  |
| OLS intercept (same)                    | 0.00e+00    | 1e-10     | yes  |
| OLS coef  (diabetes n=442 p=10)         | 0.00e+00    | 1e-10     | yes  |
| OLS intercept (same)                    | 0.00e+00    | 1e-10     | yes  |
| Ridge α=0.01 coef                       | 7.11e-15    | 1e-10     | yes  |
| Ridge α=0.01 intercept                  | 0.00e+00    | 1e-10     | yes  |
| Ridge α=0.1  coef                       | 2.13e-14    | 1e-10     | yes  |
| Ridge α=0.1  intercept                  | 1.78e-15    | 1e-10     | yes  |
| Ridge α=1.0  coef                       | 4.26e-14    | 1e-10     | yes  |
| Ridge α=1.0  intercept                  | 5.33e-15    | 1e-10     | yes  |
| Ridge α=10.0 coef                       | 1.42e-14    | 1e-10     | yes  |
| Ridge α=10.0 intercept                  | 1.78e-15    | 1e-10     | yes  |
| Lasso α=0.01 coef                       | 5.08e-07    | 1e-4      | yes  |
| Lasso α=0.01 intercept                  | 6.19e-08    | 1e-4      | yes  |
| Lasso α=0.1  coef                       | 5.07e-07    | 1e-4      | yes  |
| Lasso α=0.1  intercept                  | 6.18e-08    | 1e-4      | yes  |
| Lasso α=1.0  coef                       | 4.97e-07    | 1e-4      | yes  |
| Lasso α=1.0  intercept                  | 6.06e-08    | 1e-4      | yes  |
| α=0 Ridge vs OLS                        | 0.00e+00    | 1e-12     | yes  |
| α=0 Lasso vs OLS                        | 0.00e+00    | 1e-12     | yes  |
| Train predictions (OLS)                 | 0.00e+00    | 1e-10     | yes  |
| R² score                                | 0.00e+00    | 1e-12     | yes  |



## Conventions required to match sklearn

1. **Intercept handling**  
   When `fit_intercept=True` the design matrix and the target are *centred*
   (column means subtracted).  The intercept is recovered afterwards as
   `ȳ − x̄ᵀŵ` and is **never** included in the penalty term.

2. **Alpha scaling**  
   - Ridge (sklearn): minimise `‖y − Xw‖² + α‖w‖²`  (no 1/n factor).  
   - Lasso (sklearn): minimise `(1/(2n))‖y − Xw‖² + α‖w‖₁`.  
   Consequently the soft-threshold threshold in coordinate descent is
   `α · n / ‖Xⱼ‖²`.

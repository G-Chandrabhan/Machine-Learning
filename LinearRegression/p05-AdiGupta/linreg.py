import numpy as np 
from scipy import stats

class MyLinearRegression:
    def __init__(self,fit_intercept=True,alpha=0.0,penalty="l2",max_iter=1000):
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        
        self.coef_ = None
        self.intercept_ = 0.0
        self.fit_intercept = fit_intercept
        self.alpha = alpha
        self.penalty = penalty
        self.max_iter = max_iter
        self.tol = 1e-8

    def _validate_input(self,X,y):
        try:
            X = np.asarray(X, dtype=float)
            y = np.asarray(y, dtype=float)
        except (ValueError, TypeError) as e:
            raise TypeError("X and y must contain numeric values.") from e

        # 2. Check for empty inputs
        if X.size == 0 or y.size == 0:
            raise ValueError("Input arrays X and y cannot be empty.")

        # 3. Promote 1-D X to (n, 1) and validate final dimensions
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if X.ndim != 2:
            raise ValueError(f"Expected X to be 2-D after promotion, got {X.ndim}-D.")

        # 4. Check for mismatched sample counts
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"Mismatched sample counts: X has {X.shape[0]}, y has {y.shape[0]}."
            )

        # 5. Check for NaN values (safe now because X and y are float arrays)
        if np.isnan(X).any() or np.isnan(y).any():
            raise ValueError("Input arrays X and y must not contain NaN values.")

        return X, y
    
    def fit(self,X,y):
        X,y = self._validate_input(X,y)
        # print(f"Penalty {self.penalty} Alpha {self.alpha}")
        if not self.fit_intercept:
            x_c = X
            y_c = y
        else:
            
            X_mean = np.mean(X,axis=0)
            y_mean = np.mean(y)
    
            x_c = X - X_mean
            y_c = y - y_mean

        if self.penalty is None:
            print("Using Least Sq function.")
            w,_,_,_ = np.linalg.lstsq(x_c,y_c)
            self.coef_ = w

        elif self.penalty == "l2":
            print("using l2 penalty")
            n_features = x_c.shape[1]
            first_term = x_c.T @ x_c + self.alpha * np.eye(n_features)
            second_term = x_c.T @ y_c
            self.coef_ = np.linalg.solve(first_term,second_term)
        else:
            print("using l1 penalty")
            self.coef_ = self.solve_lasso_cd(x_c, y_c,alpha=self.alpha,max_iter=self.max_iter)
        
        if self.fit_intercept:
            self.intercept_ = y_mean - X_mean @ self.coef_
        else:
            self.intercept_ = 0.0

        # return self.coef_ ,self.intercept_
        return self

    def soft_threshold(self,z, gamma):
        return np.sign(z) * max(abs(z) - gamma, 0.0)

    def solve_lasso_cd(self,X_c, y_c, alpha=1.0, max_iter=1000, tol=1e-8):
        n_samples, n_features = X_c.shape
        w = np.zeros(n_features, dtype=float)

        if alpha == 0:
            w, _, _, _ = np.linalg.lstsq(X_c, y_c, rcond=None)
            return w

        # Precompute denominator: (1/n) * sum_i(X_{c,ij}^2)
        col_norms = np.sum(X_c**2, axis=0) / n_samples

        # Maintain current residual r = y_c - X_c @ w
        r = y_c.copy()

        for _ in range(max_iter):
            max_change = 0.0

            for j in range(n_features):
                if col_norms[j] == 0.0:
                    continue

                w_old_j = w[j]

                # Add back feature j's contribution to get partial residual r_{-j}
                r += X_c[:, j] * w_old_j

                # Compute rho_j = (1/n) * X_{c,j}^T r_{-j}
                rho_j = np.dot(X_c[:, j], r) / n_samples

                # Soft-threshold update
                w[j] = self.soft_threshold(rho_j, alpha) / col_norms[j]

                # Subtract updated feature j contribution to keep residual current
                r -= X_c[:, j] * w[j]

                max_change = max(max_change, abs(w[j] - w_old_j))

            if max_change < tol:
                break

        return w

    def predict(self,X):
        print(f"Shape of x {X.shape} Shape of coef_ {self.coef_.shape}")
        if self.coef_ is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")
        return X @ self.coef_ + self.intercept_

    def score(self, y_true,y_pred):
        """R^2 coefficient of determination."""
        # y_pred = self.predict(X)
        y = np.asarray(y_true, dtype=float).ravel()
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        if ss_tot == 0.0:
            return 0.0
        return float(1.0 - ss_res / ss_tot)


    def residual_report(self, y_true,y_pred):
        # 1. Compute predictions and residuals
        
        residuals = y_true - y_pred
        n = len(residuals)
        # print(f"length of residuals {n}")

        # --- 1. Linearity ---
        # Mean residual and Pearson correlation between fitted values and residuals
        residual_mean = float(np.mean(residuals))
        linearity_corr = (
            float(np.corrcoef(y_pred, residuals)[0, 1])
            if np.std(y_pred) > 0 and np.std(residuals) > 0
            else 0.0
        )

        # --- 2. Independence (Durbin-Watson statistic) ---
        # DW = sum((e_t - e_{t-1})^2) / sum(e_t^2), ranges from 0 to 4 (2 = no autocorrelation)
        diff_resid = np.diff(residuals)
        ss_resid = np.sum(residuals**2)
        durbin_watson = (
            float(np.sum(diff_resid**2) / ss_resid) if ss_resid > 0 else 2.0
        )

        # --- 3. Homoscedasticity (Scale-Location correlation & Breusch-Pagan style R^2) ---
        # Correlation between fitted values and absolute residuals (checks for funnel/cone spread)
        abs_resid = np.abs(residuals)
        homoscedasticity_corr = (
            float(np.corrcoef(y_pred, abs_resid)[0, 1])
            if np.std(y_pred) > 0 and np.std(abs_resid) > 0
            else 0.0
        )

        # --- 4. Normality (Skewness, Excess Kurtosis & Shapiro-Wilk / Jarque-Bera) ---
        skewness = float(stats.skew(residuals))
        kurtosis = float(stats.kurtosis(residuals))  # Fisher's excess kurtosis (0 for normal)
        jb_stat, jb_pvalue = stats.jarque_bera(residuals)

        return {
            # Raw arrays for easy plotting in analysis.ipynb
            "fitted": y_pred,
            "residuals": residuals,
            # Linearity diagnostics
            "residual_mean": residual_mean,
            "linearity_corr": linearity_corr,
            # Independence diagnostic
            "durbin_watson": durbin_watson,
            # Homoscedasticity diagnostic
            "homoscedasticity_corr": homoscedasticity_corr,
            # Normality diagnostics
            "skewness": skewness,
            "kurtosis": kurtosis,
            "jarque_bera_stat": float(jb_stat),
            "jarque_bera_pvalue": float(jb_pvalue),
        }


# from sklearn.datasets import make_regression
# from sklearn.model_selection import train_test_split 
# from sklearn.linear_model import LinearRegression
# from sklearn.metrics import r2_score

# X,y = make_regression(n_samples=500,n_features=10,n_targets=1)

# X_train,X_test,y_train,y_test = train_test_split(
#     X,y,train_size=0.8,random_state=42
# )

# # Simple linear Regression 
# my_lr = MyLinearRegression(fit_intercept=True,penalty="None",alpha=0.0)

# print(f"X shape {X.shape} y shape {y.shape}")
# print(f"X train shpe {X_train.shape} X test shape {X_test.shape}")
# # Fit the linear Model 
# my_lr.fit(X_train,y_train)

# print(f"My Linear Regression Coef_ {my_lr.coef_} and intercept {my_lr.intercept_}")

# # Make Prediction
# ols_predict = my_lr.predict(X_test)

# # R2 score
# score = my_lr.score(y_test,ols_predict)
# print(f"R2 score using My Lr {score}")

# sk_lr = LinearRegression(fit_intercept=True)
# ols_sk = sk_lr.fit(X_train,y_train)

# print(f"Sk learn Coef_ {ols_sk.coef_} and intercept {ols_sk.intercept_}")
# # predict and score from sklearn model
# sk_predict = sk_lr.predict(X_test)
# sk_score = r2_score(y_test,sk_predict)
# print(f"Sklean R2 score {sk_score}")
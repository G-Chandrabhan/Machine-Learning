import numpy as np
from sklearn.datasets import make_regression, load_diabetes
from sklearn.linear_model import LinearRegression,Ridge,Lasso
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from linreg import MyLinearRegression

# 3 different datasets
X1, y1 = make_regression(n_samples=200, n_features=5, noise=8.0, random_state=1)
X2, y2 = make_regression(n_samples=50, n_features=40, noise=5.0, random_state=2)
diabetes = load_diabetes()
X3, y3 = diabetes.data, diabetes.target

datasets = [
    ("tall thin (200x5)", X1, y1),
    ("roughly square (50x40)", X2, y2),
    ("diabetes (442x10)", X3, y3),
]

scaler = StandardScaler()
# 1. OLS Regression 
print("\n--- Our OLS vs sklearn OLS ---")
# for name, X, y in datasets:
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, train_size=0.8, random_state=1
#     )
#     sk_model = LinearRegression()
#     my_model = MyLinearRegression(fit_intercept=True,penalty="None")
    
#     X_train_scaled = scaler.fit_transform(X_train)
#     X_test_scaled = scaler.transform(X_test)

#     sk_model.fit(X_train_scaled, y_train)
#     my_model.fit(X_train_scaled, y_train)

    
#     sk_pred = sk_model.predict(X_test_scaled)
#     my_pred = my_model.predict(X_test_scaled)

#     # Max absolute differences
#     coef_diff = np.max(np.abs(sk_model.coef_ - my_model.coef_))
#     int_diff = abs(sk_model.intercept_ - my_model.intercept_)
#     pred_diff = np.max(np.abs(sk_pred - my_pred))
#     r2_diff = abs(r2_score(y_test, sk_pred) - r2_score(y_test, my_pred))

#     print(f"--- {name} ---")
#     print(f"Max coef diff:      {coef_diff:.2e}")
#     print(f"Intercept diff:     {int_diff:.2e}")
#     print(f"Max pred diff:      {pred_diff:.2e}")
#     print(f"R2 score diff:      {r2_diff:.2e}")

#     assert coef_diff < 1e-10, f"Coef mismatch on {name}"
#     assert int_diff < 1e-10, f"Intercept mismatch on {name}"
#     assert pred_diff < 1e-10, f"Prediction mismatch on {name}"
#     assert r2_diff < 1e-10, f"R2 mismatch on {name}"

# print("\nAll OLS checks passed to < 1e-10!")

# # 2. Ridge Regression
# print("\n--- Our Ridge vs sklearn Ridge ---")
# alphas_ridge = [0.01, 0.1, 1.0, 10.0]
X,y = X1,y1
# for a in alphas_ridge:
#     X_train,X_test,y_train,y_test  = train_test_split(X,y,train_size=0.8,random_state=42)

#     sk_ridge = Ridge(alpha=a)
#     my_ridge = MyLinearRegression(alpha=a,penalty="l2")

#     X_train_scaled = scaler.fit_transform(X_train)
#     X_test_scaled = scaler.transform(X_test)

#     # Fit the Ridge Model
#     sk_ridge.fit(X_train_scaled,y_train)
#     my_ridge.fit(X_train_scaled,y_train)

#     # Make prediction
#     sk_pred = sk_ridge.predict(X_test_scaled)
#     my_pred = my_ridge.predict(X_test_scaled)

#     # Max absolute differences
#     coef_diff = np.max(np.abs(sk_ridge.coef_ - my_ridge.coef_))
#     int_diff = abs(sk_ridge.intercept_ - my_ridge.intercept_)
#     pred_diff = np.max(np.abs(sk_pred - my_pred))
#     r2_diff = abs(r2_score(y_test, sk_pred) - r2_score(y_test, my_pred))

#     print(f"--- Alpha{a} ---")
#     print(f"Max coef diff:      {coef_diff:.2e}")
#     print(f"Intercept diff:     {int_diff:.2e}")
#     print(f"Max pred diff:      {pred_diff:.2e}")
#     print(f"R2 score diff:      {r2_diff:.2e}")

#     assert coef_diff < 1e-10, f"Coef mismatch on {a}"
#     assert int_diff < 1e-10, f"Intercept mismatch on {a}"
#     assert pred_diff < 1e-10, f"Prediction mismatch on {a}"
#     assert r2_diff < 1e-10, f"R2 mismatch on {a}"

# print("\nAll Ridge checks passed to < 1e-10!")


# # 3. Lasso matches to 1e-4 at three alphas (coordinate descent)
# print("\n--- MyLasso vs sklearn Lasso (tol=1e-4) ---")
# alphas_lasso = [0.01, 0.1, 1.0]

# for a in alphas_lasso:
#     X_train,X_test,y_train,y_test  = train_test_split(X,y,train_size=0.8,random_state=42)
    
#     sk_lasso = Lasso(alpha=a, tol=1e-8, max_iter=10000)
#     my_lasso = MyLinearRegression(alpha=a,penalty="l1", max_iter=10000)

#     X_train_scaled = scaler.fit_transform(X_train)
#     X_test_scaled = scaler.transform(X_test)

#     # Fit the Ridge Model
#     sk_lasso.fit(X_train_scaled,y_train)
#     my_lasso.fit(X_train_scaled,y_train)

#     # Make prediction
#     sk_pred = sk_lasso.predict(X_test_scaled)
#     my_pred = my_lasso.predict(X_test_scaled)

#     # Max absolute differences
#     print("Lasso",sk_model.coef_)
#     coef_diff = np.max(np.abs(sk_lasso.coef_ - my_lasso.coef_))
#     int_diff = abs(sk_lasso.intercept_ - my_lasso.intercept_)
#     pred_diff = np.max(np.abs(sk_pred - my_pred))
#     r2_diff = abs(r2_score(y_test, sk_pred) - r2_score(y_test, my_pred))

#     print(f"--- Alpha{a} ---")
#     print(f"Max coef diff:      {coef_diff:.2e}")
#     print(f"Intercept diff:     {int_diff:.2e}")
#     print(f"Max pred diff:      {pred_diff:.2e}")
#     print(f"R2 score diff:      {r2_diff:.2e}")

#     assert coef_diff < 1e-4, f"Coef mismatch on {a}"
#     assert int_diff < 1e-4, f"Intercept mismatch on {a}"
#     assert pred_diff < 1e-4, f"Prediction mismatch on {a}"
#     assert r2_diff < 1e-4, f"R2 mismatch on {a}"

# print("\nAll Lasso checks passed to < 1e-4!")

# 4. alpha=0, reproduces the OLS exactly 
ols = MyLinearRegression(penalty=None).fit(X,y)
ridge = MyLinearRegression(penalty="l2",alpha=0.0).fit(X,y)
lasso = MyLinearRegression(penalty="l1",alpha=0.0).fit(X,y)
# Difference 

print(f"ols coef {ols.coef_} - ridge coef {ridge.coef_}")
ridge_coef_diff = np.max(np.abs(ols.coef_ - ridge.coef_))
assert ridge_coef_diff < 1e-10, f"Coef mismatch on lasso"

print(f"ols coef_ {ols.coef_} - lasso coef_ {lasso.coef_}")
lasso_coef_diff = np.max(np.abs(ols.coef_ - lasso.coef_))
assert lasso_coef_diff < 1e-10, f"Coef mismatch on lasso"

print(f"Ridge and Lasso reproduces the OLS exactly with alpha=0.0  ")


# 5 fit_intercept=False gives a zero intercept and different coefficients
intercept_no = MyLinearRegression(fit_intercept=False,penalty=None).fit(X,y)

# 5.1 Intercept must be zero (or within floating-point noise)
assert abs(intercept_no.intercept_) < 1e-12, "Intercept should be 0.0"

# 5.2. Coefficients must actually change when intercept is turned off
coef_diff = np.max(np.abs(ols.coef_ - intercept_no.coef_))
assert coef_diff > 1e-6, f"Expected different coefs, got max diff {coef_diff}"
print(f"Coef_ with intercept True {ols.coef_}<->{ols.intercept_}\n coef_ with intercept False {intercept_no.coef_}<->{intercept_no.intercept_}")


# 6. Predictions on training data match to 1e-10
print("\n--- Predictions ---")
mine = MyLinearRegression(alpha=0.0).fit(X, y)
sk = LinearRegression().fit(X, y)
d_pred = np.max(np.abs((mine.predict(X) - sk.predict(X))))

assert d_pred < 1e-10 , f"Train prediction match"
print(f"predictions on the training data reproduce sklearn's to 1e-10")


# 8. Perfectly collinear design matrix does not crash

print("\n--- Collinear matrix ---")
X_col = np.column_stack([X, X[:, 0] * 3.0])
# print(X_col.shape)
# print(X_col[:10,0])
# print(X_col[:10,-1])
try:
    m = MyLinearRegression(penalty=None).fit(X_col, y)
    # check("collinear OLS did not crash", True, f"coef shape={m.coef_.shape}")
    assert True, f"coef shape={m.coef_.shape}"
    print("MyLinearRegression did not crash with collinear matrix")
except Exception as e:
    print("MyLinearRegression did not crash with collinear matrix")
    assert False, f"error {e}"
    

try:
    m = MyLinearRegression(alpha=1.0, penalty="l2").fit(X_col, y)
    print(f"Ridge pass the colinearity {np.all(np.isfinite(m.coef_))}")
    assert True, f"{np.all(np.isfinite(m.coef_))}"
except Exception as e:
    
    assert False, f"error {str(e)}"


# 9. p > n does not crash; Ridge gives finite answer
print("\n--- p > n ---")
rng = np.random.RandomState(0)
Xp = rng.randn(30, 80)
yp = rng.randn(30)
try:
    m = MyLinearRegression(alpha=1.0, penalty="l2").fit(Xp, yp)
    assert np.all(np.isfinite(m.coef_)) and np.isfinite(m.intercept_), "p>n Ridge finite"
except Exception as e:
    assert False ,f"p>n Ridge finite {str(e)}"

try:
    m = MyLinearRegression(alpha=0.1, penalty="l1").fit(Xp, yp)
    print("pass")
    assert np.all(np.isfinite(m.coef_)),f"p>n Lasso finite"
except Exception as e:
    print("fail")
    assert False, f"p>n Lasso finite {str(e)}"
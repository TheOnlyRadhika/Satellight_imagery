
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib

# 1. LOAD DATA

train = pd.read_csv("Data/train_multimodal.csv")
X_test = pd.read_csv("Data/test_multimodal.csv")

X = train.drop(columns=["price"])
y = train["price"]

#Log transform
y_log = np.log1p(y)

best_alpha = 10.0  #comes from the ridge regression pipeline trained in model_training.ipynb


# 3. FINAL MODEL PIPELINE

ridge_model = Pipeline([
    ("scaler", StandardScaler()),
    ("ridge", Ridge(alpha=best_alpha, random_state=42))
])


# 4. TRAIN ON FULL DATA
ridge_model.fit(X, y_log)


# 5. PREDICT ON UNSEEN TEST

y_pred_log = ridge_model.predict(X_test)
y_pred = np.expm1(y_pred_log)


# 6. SAVE PREDICTIONS

submission = pd.DataFrame({
    "id": X_test.index,
    "price": y_pred
})

submission.to_csv("predictions/23112078_final.csv", index=False)

print(" Final predictions saved!")

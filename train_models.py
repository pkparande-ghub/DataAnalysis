import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import (
    mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score
)

train_df = pd.read_csv("train_preprocessed.csv")
test_df = pd.read_csv("test_preprocessed.csv")

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

reg_features = [
    "VisitYear", "VisitMonth", "Month_Sin", "Month_Cos",
    "UserContinent_Encoded", "UserRegion_Encoded", "UserCountry_Encoded", "UserCity_Encoded",
    "AttractionType_Encoded", "AttractionCity_Encoded", "VisitMode_Encoded",
    "UserAvgRating", "UserVisitCount", "AttractionAvgRating", "AttractionPopularity", "UserModeAvgRating"
]

X_train_reg, y_train_reg = train_df[reg_features], train_df["Rating"]
X_test_reg, y_test_reg = test_df[reg_features], test_df["Rating"]

reg_models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "XGBoost": XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42, n_jobs=-1)
}

reg_results = []
best_reg_model, best_rmse = None, float("inf")

for name, model in reg_models.items():
    model.fit(X_train_reg, y_train_reg)
    preds = model.predict(X_test_reg)
    
    mse = mean_squared_error(y_test_reg, preds)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test_reg, preds)
    
    reg_results.append({"Model": name, "MSE": round(mse, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4)})
    if rmse < best_rmse:
        best_rmse = rmse
        best_reg_model = model

print("=== Regression Model Comparison ===")
print(pd.DataFrame(reg_results))
joblib.dump(best_reg_model, "best_regression_model.pkl")

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

clf_features = [
    "VisitYear", "VisitMonth", "Month_Sin", "Month_Cos",
    "UserContinent_Encoded", "UserRegion_Encoded", "UserCountry_Encoded", "UserCity_Encoded",
    "AttractionType_Encoded", "AttractionCity_Encoded",
    "UserAvgRating", "UserVisitCount", "AttractionAvgRating", "AttractionPopularity"
]

X_train_clf, y_train_clf = train_df[clf_features], train_df["VisitMode_Encoded"]
X_test_clf, y_test_clf = test_df[clf_features], test_df["VisitMode_Encoded"]

clf_models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42, n_jobs=-1),
    "LightGBM": LGBMClassifier(n_estimators=100, learning_rate=0.1, class_weight="balanced", random_state=42, verbose=-1)
}

clf_results = []
best_clf_model, best_f1 = None, -1

for name, model in clf_models.items():
    model.fit(X_train_clf, y_train_clf)
    preds = model.predict(X_test_clf)
    
    acc = accuracy_score(y_test_clf, preds)
    prec = precision_score(y_test_clf, preds, average="weighted", zero_division=0)
    rec = recall_score(y_test_clf, preds, average="weighted", zero_division=0)
    f1 = f1_score(y_test_clf, preds, average="weighted", zero_division=0)
    
    clf_results.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4)
    })
    if f1 > best_f1:
        best_f1 = f1
        best_clf_model = model

print("\n=== Classification Model Comparison ===")
print(pd.DataFrame(clf_results))
joblib.dump(best_clf_model, "best_classification_model.pkl")

from scipy.sparse.linalg import svds
from sklearn.metrics.pairwise import cosine_similarity

# Load unscaled cleaned data for readable attraction names & raw ratings
raw_df = pd.read_csv("cleaned_tourism_data.csv")

# --- A. Collaborative Filtering (Truncated SVD on User-Item Matrix) ---
user_item = train_df.pivot_table(index="UserId", columns="AttractionId", values="Rating", fill_value=0)
user_ids = user_item.index.tolist()
attraction_ids = user_item.columns.tolist()

# Demean ratings per user and apply SVD
matrix = user_item.values
user_ratings_mean = np.mean(matrix, axis=1)
matrix_demeaned = matrix - user_ratings_mean.reshape(-1, 1)

k = min(20, min(matrix.shape) - 1)
U, sigma, Vt = svds(matrix_demeaned, k=k)
sigma = np.diag(sigma)
predicted_ratings = np.dot(np.dot(U, sigma), Vt) + user_ratings_mean.reshape(-1, 1)
cf_preds_df = pd.DataFrame(predicted_ratings, index=user_ids, columns=attraction_ids)

# Evaluate Collaborative Filtering RMSE on overlapping Test pairs
eval_pairs = test_df[test_df["UserId"].isin(user_ids) & test_df["AttractionId"].isin(attraction_ids)]
actuals = eval_pairs["Rating"].values
preds = [cf_preds_df.loc[u, a] for u, a in zip(eval_pairs["UserId"], eval_pairs["AttractionId"])]
cf_rmse = np.sqrt(mean_squared_error(actuals, preds))
print(f"\nCollaborative Filtering RMSE: {cf_rmse:.4f}")

# --- B. Content-Based Filtering (Attraction Feature Similarity) ---
items_meta = raw_df[["AttractionId", "Attraction", "AttractionType", "AttractionCity", "AttractionAddress"]].drop_duplicates("AttractionId")
item_features = pd.get_dummies(items_meta.set_index("AttractionId")[["AttractionType", "AttractionCity"]])
content_sim = cosine_similarity(item_features)
content_sim_df = pd.DataFrame(content_sim, index=item_features.index, columns=item_features.index)

# Save artifacts for Streamlit app
cf_preds_df.to_pickle("cf_predictions.pkl")
content_sim_df.to_pickle("content_similarity.pkl")
items_meta.to_csv("attractions_metadata.csv", index=False)

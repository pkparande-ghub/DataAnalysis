import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

df = pd.read_csv("cleaned_tourism_data.csv")

# Split data first to avoid data leakage
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

# --- A. User-Level Aggregations (from Train only) ---
user_stats = train_df.groupby("UserId").agg(
    UserAvgRating=("Rating", "mean"),
    UserVisitCount=("TransactionId", "count")
).reset_index()

# --- B. Attraction-Level Aggregations (from Train only) ---
attraction_stats = train_df.groupby("AttractionId").agg(
    AttractionAvgRating=("Rating", "mean"),
    AttractionPopularity=("TransactionId", "count")
).reset_index()

# --- C. User-VisitMode Aggregations (average rating per user per visit mode) ---
user_mode_stats = train_df.groupby(["UserId", "VisitMode"]).agg(
    UserModeAvgRating=("Rating", "mean")
).reset_index()

# Merge aggregated features into Train and Test
global_avg_rating = train_df["Rating"].mean()

for dataset in [train_df, test_df]:
    dataset = dataset.merge(user_stats, on="UserId", how="left")
    dataset = dataset.merge(attraction_stats, on="AttractionId", how="left")
    dataset = dataset.merge(user_mode_stats, on=["UserId", "VisitMode"], how="left")

# Helper function to apply merges cleanly and fill unseen test users/attractions
def add_engineered_features(data):
    data = data.merge(user_stats, on="UserId", how="left")
    data = data.merge(attraction_stats, on="AttractionId", how="left")
    data = data.merge(user_mode_stats, on=["UserId", "VisitMode"], how="left")
    
    # Fill cold-start / unseen IDs in test set with global averages or 0
    data["UserAvgRating"] = data["UserAvgRating"].fillna(global_avg_rating)
    data["UserVisitCount"] = data["UserVisitCount"].fillna(0)
    data["AttractionAvgRating"] = data["AttractionAvgRating"].fillna(global_avg_rating)
    data["AttractionPopularity"] = data["AttractionPopularity"].fillna(0)
    data["UserModeAvgRating"] = data["UserModeAvgRating"].fillna(data["UserAvgRating"])
    return data

train_df = add_engineered_features(train_df)
test_df = add_engineered_features(test_df)

for data in [train_df, test_df]:
    # Cyclical month encoding
    data["Month_Sin"] = np.sin(2 * np.pi * data["VisitMonth"] / 12)
    data["Month_Cos"] = np.cos(2 * np.pi * data["VisitMonth"] / 12)
    
    # Domestic vs. International travel indicator (if AttractionCountry exists)
    if "AttractionCountry" in data.columns:
        data["IsDomestic"] = (data["UserCountry"] == data["AttractionCountry"]).astype(int)

categorical_cols = [
    "UserContinent", "UserRegion", "UserCountry", "UserCity",
    "AttractionType", "AttractionCity"
]

encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    # Fit on combined unique values + 'Unknown' to handle unseen categories safely
    unique_vals = list(train_df[col].astype(str).unique()) + ["Unknown"]
    le.fit(unique_vals)
    
    train_df[col + "_Encoded"] = le.transform(train_df[col].astype(str))
    
    # Map unseen test categories to 'Unknown'
    test_col = test_df[col].astype(str).apply(lambda x: x if x in le.classes_ else "Unknown")
    test_df[col + "_Encoded"] = le.transform(test_col)
    
    encoders[col] = le

# Encode VisitMode separately (since it is BOTH a feature for Regression and the TARGET for Classification)
visit_mode_encoder = LabelEncoder()
train_df["VisitMode_Encoded"] = visit_mode_encoder.fit_transform(train_df["VisitMode"].astype(str))
test_df["VisitMode_Encoded"] = visit_mode_encoder.transform(test_df["VisitMode"].astype(str))
encoders["VisitMode"] = visit_mode_encoder

# Save encoders for Day 6 Streamlit app
joblib.dump(encoders, "label_encoders.pkl")

num_cols = [
    "VisitYear", "VisitMonth", "Month_Sin", "Month_Cos",
    "UserAvgRating", "UserVisitCount", "AttractionAvgRating", "AttractionPopularity"
]

scaler = StandardScaler()
train_df[num_cols] = scaler.fit_transform(train_df[num_cols])
test_df[num_cols] = scaler.transform(test_df[num_cols])

# Save scaler and lookup tables for Streamlit inference
joblib.dump(scaler, "scaler.pkl")
user_stats.to_csv("user_stats_lookup.csv", index=False)
attraction_stats.to_csv("attraction_stats_lookup.csv", index=False)

# Save final train and test datasets
train_df.to_csv("train_preprocessed.csv", index=False)
test_df.to_csv("test_preprocessed.csv", index=False)

print("Preprocessing complete! Train shape:", train_df.shape, "| Test shape:", test_df.shape)

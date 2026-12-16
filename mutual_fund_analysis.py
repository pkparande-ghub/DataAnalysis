import pandas as pd
import numpy as np  
from sklearn.preprocessing import MinMaxScaler

# -------------------------------------------------------------
# STAGE 1: Data Import & Cleaning
# -------------------------------------------------------------
df = pd.read_csv('../Data/Raw/comprehensive_mutual_funds_data.csv')

# Handle missing values & format columns
df['rating'] = df['rating'].fillna(df['rating'].median())
df['returns_3yr'] = df['returns_3yr'].fillna(df['returns_1yr'])
df['returns_5yr'] = df['returns_5yr'].fillna(df['returns_3yr'])

# Save cleaned master copy for Power BI
df.to_csv('../Data/Processed/cleaned_mutual_funds_data.csv', index=False)

# -------------------------------------------------------------
# STAGE 3 & 4: Normalization & Custom Scoring
# -------------------------------------------------------------
scaler = MinMaxScaler()

# Define features for scaling
features_to_scale = ['returns_3yr', 'expense_ratio', 'fund_age_yr', 'returns_1yr']
scaled_df = pd.DataFrame(scaler.fit_transform(df[features_to_scale]), columns=[f'{col}_norm' for col in features_to_scale])

# Inverse expense ratio so lower expense = higher score
scaled_df['expense_ratio_inv_norm'] = 1 - scaled_df['expense_ratio_norm']

# Custom composite scoring formula
# Weights: 40% 3Yr Return, 25% Low Expense, 20% Fund Age, 15% 1Yr Return consistency
df['composite_score'] = (
    0.40 * scaled_df['returns_3yr_norm'] +
    0.25 * scaled_df['expense_ratio_inv_norm'] +
    0.20 * scaled_df['fund_age_yr_norm'] +
    0.15 * scaled_df['returns_1yr_norm']
)

# -------------------------------------------------------------
# STAGE 5: Top 30 Export (Excel)
# -------------------------------------------------------------
top_30 = df.sort_values(by='composite_score', ascending=False).head(30)

top_30.to_excel('../Data/Processed/Top_30_Mutual_Funds.xlsx', index=False, sheet_name='Top_30_Funds')
print("Top 30 Excel created successfully!")

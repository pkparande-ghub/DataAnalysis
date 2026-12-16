import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

st.set_page_config(page_title="Tourism Experience Analytics", page_icon="🌍", layout="wide")

# --- 1. Load Cached Models & Data ---
@st.cache_resource
def load_artifacts():
    clf_model = joblib.load("best_classification_model.pkl")
    reg_model = joblib.load("best_regression_model.pkl")
    encoders = joblib.load("label_encoders.pkl")
    scaler = joblib.load("scaler.pkl")
    cf_preds = pd.read_pickle("cf_predictions.pkl")
    content_sim = pd.read_pickle("content_similarity.pkl")
    return clf_model, reg_model, encoders, scaler, cf_preds, content_sim

@st.cache_data
def load_data():
    raw_df = pd.read_csv("cleaned_tourism_data.csv")
    items_meta = pd.read_csv("attractions_metadata.csv")
    user_stats = pd.read_csv("user_stats_lookup.csv")
    attr_stats = pd.read_csv("attraction_stats_lookup.csv")
    return raw_df, items_meta, user_stats, attr_stats

clf_model, reg_model, encoders, scaler, cf_preds, content_sim = load_artifacts()
raw_df, items_meta, user_stats, attr_stats = load_data()

# Helper to encode categories safely
def safe_encode(col_name, val):
    le = encoders[col_name]
    val_str = str(val)
    return le.transform([val_str if val_str in le.classes_ else "Unknown"])[0]

# --- 2. Sidebar: User Profile & Trip Inputs ---
st.sidebar.header("🧭 Traveler Profile & Trip Details")

user_type = st.sidebar.radio("Traveler Status", ["Existing User (ID)", "New Visitor"])
if user_type == "Existing User (ID)":
    selected_user = st.sidebar.selectbox("Select User ID", sorted(raw_df["UserId"].unique()))
    user_row = raw_df[raw_df["UserId"] == selected_user].iloc[0]
    u_continent, u_region, u_country, u_city = (
        user_row["UserContinent"], user_row["UserRegion"], user_row["UserCountry"], user_row["UserCity"]
    )
    st.sidebar.info(f"📍 Location: {u_city}, {u_country} ({u_continent})")
else:
    selected_user = None
    u_continent = st.sidebar.selectbox("Continent", sorted(raw_df["UserContinent"].unique()))
    u_region = st.sidebar.selectbox("Region", sorted(raw_df[raw_df["UserContinent"] == u_continent]["UserRegion"].unique()))
    u_country = st.sidebar.selectbox("Country", sorted(raw_df[raw_df["UserRegion"] == u_region]["UserCountry"].unique()))
    u_city = st.sidebar.selectbox("City", sorted(raw_df[raw_df["UserCountry"] == u_country]["UserCity"].unique()))

visit_year = st.sidebar.slider("Visit Year", 2015, 2026, 2025)
visit_month = st.sidebar.slider("Visit Month", 1, 12, 6)
pref_type = st.sidebar.selectbox("Preferred Attraction Type", sorted(items_meta["AttractionType"].dropna().unique()))
target_attraction = st.sidebar.selectbox("Select Attraction to Rate/Inspect", sorted(items_meta["Attraction"].dropna().unique()))

# --- 3. Main Dashboard Tabs ---
st.title("🌍 Tourism Experience Analytics & Recommendation System")
tab1, tab2, tab3 = st.tabs(["🔮 Predictions (Visit Mode & Rating)", "🎯 Attraction Recommendations", "📊 Tourism Analytics Dashboard"])

# Prepare feature vector for ML predictions
attr_info = items_meta[items_meta["Attraction"] == target_attraction].iloc[0]
attr_id = attr_info["AttractionId"]

u_stat = user_stats[user_stats["UserId"] == selected_user] if selected_user else pd.DataFrame()
u_avg_rating = u_stat["UserAvgRating"].values[0] if not u_stat.empty else raw_df["Rating"].mean()
u_visit_count = u_stat["UserVisitCount"].values[0] if not u_stat.empty else 0

a_stat = attr_stats[attr_stats["AttractionId"] == attr_id]
a_avg_rating = a_stat["AttractionAvgRating"].values[0] if not a_stat.empty else raw_df["Rating"].mean()
a_pop = a_stat["AttractionPopularity"].values[0] if not a_stat.empty else 0

month_sin = np.sin(2 * np.pi * visit_month / 12)
month_cos = np.cos(2 * np.pi * visit_month / 12)

num_input = pd.DataFrame([[
    visit_year, visit_month, month_sin, month_cos,
    u_avg_rating, u_visit_count, a_avg_rating, a_pop
]], columns=[
    "VisitYear", "VisitMonth", "Month_Sin", "Month_Cos",
    "UserAvgRating", "UserVisitCount", "AttractionAvgRating", "AttractionPopularity"
])
scaled_nums = scaler.transform(num_input)[0]

# --- TAB 1: CLASSIFICATION & REGRESSION ---
with tab1:
    st.subheader("Live Machine Learning Predictions")
    
    clf_input = pd.DataFrame([[
        scaled_nums[0], scaled_nums[1], scaled_nums[2], scaled_nums[3],
        safe_encode("UserContinent", u_continent),
        safe_encode("UserRegion", u_region),
        safe_encode("UserCountry", u_country),
        safe_encode("UserCity", u_city),
        safe_encode("AttractionType", attr_info["AttractionType"]),
        safe_encode("AttractionCity", attr_info["AttractionCity"]),
        scaled_nums[4], scaled_nums[5], scaled_nums[6], scaled_nums[7]
    ]], columns=[
        "VisitYear", "VisitMonth", "Month_Sin", "Month_Cos",
        "UserContinent_Encoded", "UserRegion_Encoded", "UserCountry_Encoded", "UserCity_Encoded",
        "AttractionType_Encoded", "AttractionCity_Encoded",
        "UserAvgRating", "UserVisitCount", "AttractionAvgRating", "AttractionPopularity"
    ])

    pred_mode_idx = clf_model.predict(clf_input)[0]
    pred_mode_label = encoders["VisitMode"].inverse_transform([pred_mode_idx])[0]

    # Regression input uses predicted VisitMode
    reg_input = clf_input.copy()
    reg_input.insert(10, "VisitMode_Encoded", pred_mode_idx)
    reg_input["UserModeAvgRating"] = u_avg_rating
    pred_rating = float(np.clip(reg_model.predict(reg_input)[0], 1.0, 5.0))

    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Visit Mode", pred_mode_label)
    col2.metric(f"Predicted Rating ({target_attraction})", f"{pred_rating:.2f} / 5.00")
    col3.metric("Attraction Historical Avg", f"{a_avg_rating:.2f} / 5.00")

# --- TAB 2: PERSONALIZED RECOMMENDATIONS ---
with tab2:
    st.subheader("Top Recommended Attractions")
    top_n = st.slider("Number of Recommendations", 5, 15, 5)

    if selected_user in cf_preds.index:
        st.caption(f"Showing **Collaborative Filtering** recommendations tailored to User #{selected_user}'s history.")
        visited = set(raw_df[raw_df["UserId"] == selected_user]["AttractionId"])
        scores = cf_preds.loc[selected_user].drop(labels=list(visited), errors="ignore")
        top_ids = scores.sort_values(ascending=False).head(top_n).index
        recs = items_meta[items_meta["AttractionId"].isin(top_ids)].copy()
        recs["PredictedScore"] = recs["AttractionId"].map(scores).round(2)
        recs = recs.sort_values(by="PredictedScore", ascending=False)
    else:
        st.caption(f"Showing **Content-Based** recommendations matching **{pref_type}** and **{target_attraction}**.")
        if attr_id in content_sim.index:
            sim_scores = content_sim[attr_id].drop(labels=[attr_id], errors="ignore")
            top_ids = sim_scores.sort_values(ascending=False).head(top_n).index
            recs = items_meta[items_meta["AttractionId"].isin(top_ids)].copy()
            recs["SimilarityScore"] = recs["AttractionId"].map(sim_scores).round(2)
            recs = recs.sort_values(by="SimilarityScore", ascending=False)
        else:
            recs = items_meta[items_meta["AttractionType"] == pref_type].head(top_n)

    st.dataframe(recs[["Attraction", "AttractionType", "AttractionCity", "AttractionAddress"]], use_container_width=True)

# --- TAB 3: EDA ANALYTICS DASHBOARD ---
with tab3:
    st.subheader("Tourism Trends & Visitor Insights")
    c1, c2 = st.columns(2)

    with c1:
        top_types = raw_df["AttractionType"].value_counts().reset_index()
        top_types.columns = ["AttractionType", "Visits"]
        fig1 = px.bar(top_types.head(10), x="Visits", y="AttractionType", orientation="h", title="Top 10 Most Visited Attraction Types")
        st.plotly_chart(fig1, use_container_width=True)

    with c2:
        mode_dist = raw_df["VisitMode"].value_counts().reset_index()
        mode_dist.columns = ["VisitMode", "Count"]
        fig2 = px.pie(mode_dist, names="VisitMode", values="Count", title="Visitor Segments by Visit Mode", hole=0.4)
        st.plotly_chart(fig2, use_container_width=True)

    continent_visits = raw_df.groupby(["UserContinent", "VisitMode"]).size().reset_index(name="Visits")
    fig3 = px.bar(continent_visits, x="UserContinent", y="Visits", color="VisitMode", barmode="group", title="Visit Modes Across User Continents")
    st.plotly_chart(fig3, use_container_width=True)

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
df = pd.read_csv("cleaned_tourism_data.csv")

unique_users = df.drop_duplicates(subset=["UserId"])

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 1. Users by Continent
continent_counts = unique_users["UserContinent"].value_counts()
sns.barplot(x=continent_counts.values, y=continent_counts.index, ax=axes[0], palette="viridis")
axes[0].set_title("Users by Continent")
axes[0].set_xlabel("Number of Users")

# 2. Top 10 User Regions
region_counts = unique_users["UserRegion"].value_counts().head(10)
sns.barplot(x=region_counts.values, y=region_counts.index, ax=axes[1], palette="magma")
axes[1].set_title("Top 10 User Regions")
axes[1].set_xlabel("Number of Users")

# 3. Top 10 User Countries
country_counts = unique_users["UserCountry"].value_counts().head(10)
sns.barplot(x=country_counts.values, y=country_counts.index, ax=axes[2], palette="coolwarm")
axes[2].set_title("Top 10 User Countries")
axes[2].set_xlabel("Number of Users")

plt.tight_layout()
plt.show()


# Aggregate visits and average rating per Attraction Type
type_stats = df.groupby("AttractionType").agg(
    VisitCount=("TransactionId", "count"),
    AvgRating=("Rating", "mean")
).sort_values(by="VisitCount", ascending=False)

print(type_stats)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Plot 1: Most Visited Attraction Types
sns.barplot(x=type_stats["VisitCount"], y=type_stats.index, ax=axes[0], palette="Blues_r")
axes[0].set_title("Total Visits by Attraction Type")
axes[0].set_xlabel("Number of Visits")

# Plot 2: Highest Rated Attraction Types
type_by_rating = type_stats.sort_values(by="AvgRating", ascending=False)
sns.barplot(x=type_by_rating["AvgRating"], y=type_by_rating.index, ax=axes[1], palette="Greens_r")
axes[1].set_title("Average Rating by Attraction Type")
axes[1].set_xlabel("Average Rating (1–5)")
axes[1].set_xlim(0, 5)

plt.tight_layout()
plt.show()

# Also inspect Rating distribution overall
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Rating", palette="Set2")
plt.title("Overall Distribution of Ratings")
plt.show()


fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 1. Visit Mode across Continents (Normalized to % per Continent)
continent_mode = pd.crosstab(df["UserContinent"], df["VisitMode"], normalize="index") * 100
continent_mode.plot(kind="bar", stacked=True, ax=axes[0], colormap="tab10")
axes[0].set_title("Visit Mode Share (%) by User Continent")
axes[0].set_ylabel("Percentage (%)")
axes[0].legend(title="Visit Mode", bbox_to_anchor=(1.05, 1))

# 2. Seasonality: Monthly Visits by Visit Mode
monthly_mode = df.groupby(["VisitMonth", "VisitMode"]).size().unstack(fill_value=0)
monthly_mode.plot(kind="line", marker="o", ax=axes[1])
axes[1].set_title("Seasonal Trends: Visits per Month by Visit Mode")
axes[1].set_xlabel("Month (1 = Jan, 12 = Dec)")
axes[1].set_ylabel("Number of Visits")
axes[1].set_xticks(range(1, 13))

plt.tight_layout()
plt.show()

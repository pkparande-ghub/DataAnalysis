import pandas as pd

# Load datasets
transactions = pd.read_excel("Transaction.xlsx")
users = pd.read_excel("User.xlsx")
cities = pd.read_excel("City.xlsx")
attractions = pd.read_excel("Item.xlsx")
attraction_types = pd.read_excel("Type.xlsx")
visit_modes = pd.read_excel("Mode.xlsx")
continents = pd.read_excel("Continent.xlsx")
countries = pd.read_excel("Country.xlsx")
regions = pd.read_excel("Region.xlsx")

# 1. Merge Transactions with Users
df = transactions.merge(users, on="UserId", how="left")

# 2. Merge User Location Hierarchy (City -> Country -> Region -> Continent)
df = df.merge(cities, on="CityId", how="left").rename(columns={"CityName": "UserCity"})
# Handle duplicate CountryId if it exists in both User.xlsx and City.xlsx
if "CountryId_x" in df.columns:
    df["CountryId"] = df["CountryId_x"].fillna(df["CountryId_y"])
    df = df.drop(columns=["CountryId_x", "CountryId_y"])

# Merge Country (also pull RegionId in case it wasn't in User.xlsx)
country_cols = [c for c in ["CountryId", "Country", "RegionId"] if c in countries.columns]
df = df.merge(countries[country_cols], on="CountryId", how="left", suffixes=("", "_drop")).rename(columns={"Country": "UserCountry"})
df = df.drop(columns=[c for c in df.columns if c.endswith("_drop")])

# Merge Region (also pull ContinentId in case it wasn't in User.xlsx)
region_cols = [c for c in ["RegionId", "Region", "ContinentId"] if c in regions.columns]
df = df.merge(regions[region_cols], on="RegionId", how="left", suffixes=("", "_drop")).rename(columns={"Region": "UserRegion"})
df = df.drop(columns=[c for c in df.columns if c.endswith("_drop")])

# Merge Continent
df = df.merge(continents, on="ContinentId", how="left").rename(columns={"Continent": "UserContinent"})

# 3. Merge Visit Mode cleanly without _x / _y column conflicts
if "VisitModeId" in df.columns and "VisitMode" not in df.columns:
    df = df.merge(visit_modes, on="VisitModeId", how="left")
else:
    # Transaction uses 'VisitMode' as the ID; map it using Visit_Mode.xlsx
    mode_map = dict(zip(visit_modes["VisitModeId"], visit_modes["VisitMode"]))
    df["VisitMode"] = df["VisitMode"].map(mode_map).fillna("Unknown")

    
# 4. Merge Attractions (Item Data) and Attraction Type
df = df.merge(attractions, on="AttractionId", how="left")
df = df.merge(attraction_types, on="AttractionTypeId", how="left")

# 5. Merge Attraction City (using AttractionCityId)
df = df.merge(
    cities[["CityId", "CityName"]], 
    left_on="AttractionCityId", 
    right_on="CityId", 
    how="left"
).rename(columns={"CityName": "AttractionCity"})

# Safely drop the duplicate CityId column created by the merge
if "CityId_y" in df.columns:
    df = df.drop(columns=["CityId_y"])
    if "CityId_x" in df.columns:
        df = df.rename(columns={"CityId_x": "CityId"})

# Check missing values
print("Missing values before cleaning:\n", df.isnull().sum())

# Drop rows missing critical IDs or target variables
df = df.dropna(subset=["UserId", "AttractionId", "Rating"])

# Fill missing location names with Unknown
location_cols = ["UserCity", "UserCountry", "UserRegion", "UserContinent", "AttractionCity"]
df[location_cols] = df[location_cols].fillna("Unknown")

# Fix inconsistent spellings/whitespace in text columns
text_cols = ["UserCity", "AttractionCity", "VisitMode", "AttractionType", "Attraction"]
for col in text_cols:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip().str.title()

# Filter Rating outliers (keep strictly 1 to 5)
df = df[(df["Rating"] >= 1) & (df["Rating"] <= 5)]

# Remove duplicate transactions if any exist
df = df.drop_duplicates(subset=["TransactionId"])

# Clean Year and Month columns
df["VisitYear"] = pd.to_numeric(df["VisitYear"], errors="coerce").astype("Int64")
df["VisitMonth"] = pd.to_numeric(df["VisitMonth"], errors="coerce").astype("Int64")

# Keep only valid months (1-12)
df = df[df["VisitMonth"].between(1, 12)]

# Export final cleaned dataset
df.to_csv("cleaned_tourism_data.csv", index=False)
print("Saved cleaned dataset with shape:", df.shape)

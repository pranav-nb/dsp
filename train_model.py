# ================================================================
# Advanced Food Delivery Time Prediction
# Ensemble Model (XGBoost + RandomForest + Linear Regression)
# With GridSearchCV Hyperparameter Tuning for XGBoost
# ================================================================

import pandas as pd
import numpy as np
from geopy.distance import geodesic
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression
import xgboost as xgb
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

# ------------------------------------------------
# [Step 1] Load Data
# ------------------------------------------------
print("\n--- [Step 1] Loading Data ---")
try:
    df = pd.read_excel("Food Delivery Time Prediction Case Study.xlsx")
    print("✅ Data loaded successfully.")
except FileNotFoundError:
    print("❌ Error: Excel file not found.")
    exit()

# ------------------------------------------------
# [Step 2] Calculate Geodesic Distance
# ------------------------------------------------
print("Calculating geodesic distance...")

def calc_distance(row):
    try:
        return geodesic(
            (row['Restaurant_latitude'], row['Restaurant_longitude']),
            (row['Delivery_location_latitude'], row['Delivery_location_longitude'])
        ).km
    except Exception:
        return np.nan

df['distance_km'] = df.apply(calc_distance, axis=1)
df['distance_km'].fillna(df['distance_km'].median(), inplace=True)

# Clip outliers
p99 = df['distance_km'].quantile(0.99)
df['distance_clipped'] = df['distance_km'].clip(upper=p99)

# ------------------------------------------------
# [Step 3] Encode categorical columns
# ------------------------------------------------
df['Type_of_order'] = df['Type_of_order'].str.strip()
df['Type_of_vehicle'] = df['Type_of_vehicle'].str.strip()

vehicle_map = {'bicycle': 0, 'electric_scooter': 1, 'scooter': 2, 'motorcycle': 3}
df['Type_of_vehicle_encoded'] = df['Type_of_vehicle'].map(vehicle_map).fillna(0)

df = pd.get_dummies(df, columns=['Type_of_order'], drop_first=True)

# ------------------------------------------------
# [Step 4] Clean Ratings
# ------------------------------------------------
df['Delivery_person_Ratings'] = pd.to_numeric(df['Delivery_person_Ratings'], errors='coerce')
df['Delivery_person_Ratings'].fillna(df['Delivery_person_Ratings'].median(), inplace=True)

# ------------------------------------------------
# [Step 5] Add Geospatial Clusters
# ------------------------------------------------
print("Clustering restaurants into regions (KMeans)...")
coords = df[['Restaurant_latitude', 'Restaurant_longitude']]
kmeans = KMeans(n_clusters=8, random_state=42)
df['region'] = kmeans.fit_predict(coords)
df = pd.get_dummies(df, columns=['region'], prefix='region', drop_first=True)

# ------------------------------------------------
# [Step 6] Advanced Feature Engineering
# ------------------------------------------------
df['rating_zscore'] = (df['Delivery_person_Ratings'] - df['Delivery_person_Ratings'].mean()) / df['Delivery_person_Ratings'].std()
df['vehicle_distance_interaction'] = df['distance_km'] / (df['Type_of_vehicle_encoded'] + 1)
df['distance_squared'] = df['distance_km'] ** 2
df['log_distance'] = np.log1p(df['distance_km'])

# ------------------------------------------------
# [Step 7] Prepare Final Dataset
# ------------------------------------------------
target = 'Time_taken(min)'
base_features = [
    'distance_clipped', 'Type_of_vehicle_encoded', 'Delivery_person_Age',
    'Delivery_person_Ratings', 'rating_zscore', 'vehicle_distance_interaction',
    'distance_squared', 'log_distance'
]
order_cols = [c for c in df.columns if c.startswith('Type_of_order_')]
region_cols = [c for c in df.columns if c.startswith('region_')]
features = base_features + order_cols + region_cols

df_model = df[features + [target]].dropna()
X = df_model[features]
y = df_model[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# ------------------------------------------------
# [Step 8] XGBoost Hyperparameter Tuning
# ------------------------------------------------
print("\n--- [Step 8] GridSearchCV: Tuning XGBoost Parameters ---")

xgb_base = xgb.XGBRegressor(
    objective='reg:squarederror',
    random_state=42,
    n_estimators=300,
    n_jobs=-1
)

param_grid = {
    'max_depth': [5, 7],
    'learning_rate': [0.03, 0.05],
    'subsample': [0.8, 0.9],
    'colsample_bytree': [0.7, 0.8],
    'reg_lambda': [1, 1.5],
    'reg_alpha': [0.5, 0.8]
}

grid = GridSearchCV(
    estimator=xgb_base,
    param_grid=param_grid,
    cv=3,
    scoring='r2',
    verbose=1,
    n_jobs=-1
)

grid.fit(X_train, y_train)
best_xgb = grid.best_estimator_
print(f"✅ Best Params: {grid.best_params_}")

# ------------------------------------------------
# [Step 9] Ensemble: Stacking with RandomForest + Linear Regression
# ------------------------------------------------
print("\n--- [Step 9] Building Stacking Ensemble ---")

rf_model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
lr_model = LinearRegression()

stacked_model = StackingRegressor(
    estimators=[('xgb', best_xgb), ('rf', rf_model)],
    final_estimator=lr_model,
    n_jobs=-1,
    passthrough=True
)

stacked_model.fit(X_train, y_train)

# ------------------------------------------------
# [Step 10] Evaluation
# ------------------------------------------------
print("\n--- [Step 10] Model Evaluation ---")
y_pred = stacked_model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"RMSE: {rmse:.2f} min")
print(f"MAE:  {mae:.2f} min")
print(f"R²:   {r2:.2f}")

# ------------------------------------------------
# [Step 11] Feature Importance (from best XGBoost)
# ------------------------------------------------
importance = pd.Series(best_xgb.feature_importances_, index=features).sort_values(ascending=False)
print("\n--- [Step 11] Top 15 Feature Importances ---")
print(importance.head(15))

# ------------------------------------------------
# [Step 12] Visualization
# ------------------------------------------------
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.xlabel("Actual Time (min)")
plt.ylabel("Predicted Time (min)")
plt.title("Predicted vs Actual Delivery Time (Stacked Model)")
plt.grid(True)
plt.savefig("stacked_predicted_vs_actual.png")

plt.figure(figsize=(8,5))
importance.head(10).plot(kind='barh')
plt.title("Top 10 Feature Importances (XGBoost)")
plt.xlabel("Importance")
plt.savefig("stacked_feature_importance.png")

print("\n✅ --- Script Finished Successfully ---")

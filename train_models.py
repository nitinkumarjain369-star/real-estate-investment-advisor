# =============================================
# REAL ESTATE INVESTMENT ADVISOR
# Step 1 + 3 + 4: Preprocessing + Model Training + MLflow
# =============================================

import pandas as pd
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import (accuracy_score, precision_score, recall_score, roc_auc_score,
                              mean_squared_error, mean_absolute_error, r2_score, f1_score)
import mlflow
import mlflow.sklearn

# =============================================
# STEP 1: LOAD AND PREPROCESS DATA
# =============================================

print("Loading data...")
df = pd.read_csv('india_housing_prices.csv')
print(f"Dataset shape: {df.shape}")

# --- Handle Missing Values ---
df.fillna({
    'BHK': df['BHK'].median(),
    'Size_in_SqFt': df['Size_in_SqFt'].median(),
    'Price_in_Lakhs': df['Price_in_Lakhs'].median(),
    'Price_per_SqFt': df['Price_per_SqFt'].median(),
    'Floor_No': df['Floor_No'].median(),
    'Total_Floors': df['Total_Floors'].median(),
    'Age_of_Property': df['Age_of_Property'].median(),
    'Nearby_Schools': df['Nearby_Schools'].median(),
    'Nearby_Hospitals': df['Nearby_Hospitals'].median(),
    'Parking_Space': 0,
    'Furnished_Status': 'Unfurnished',
    'Security': 'No',
    'Amenities': 'None',
    'Facing': 'North',
    'Owner_Type': 'Owner',
    'Availability_Status': 'Available',
    'Public_Transport_Accessibility': 'Low',
}, inplace=True)

# --- Remove Duplicates ---
df.drop_duplicates(inplace=True)

# --- Feature Engineering ---
df['Price_per_SqFt_Calc'] = df['Price_in_Lakhs'] / df['Size_in_SqFt']
df['Amenities_Count'] = df['Amenities'].apply(lambda x: len(str(x).split(',')) if pd.notna(x) else 0)
df['Is_RERA'] = df['Availability_Status'].apply(lambda x: 1 if x == 'Ready_to_Move' else 0)
df['Floor_Ratio'] = df['Floor_No'] / (df['Total_Floors'] + 1)

# --- Create Target 1: Good Investment (Classification) ---
# Rule: Price <= median AND Price_per_SqFt <= median = Good Investment
median_price = df['Price_in_Lakhs'].median()
median_ppsqft = df['Price_per_SqFt'].median()
df['Good_Investment'] = ((df['Price_in_Lakhs'] <= median_price) &
                          (df['Price_per_SqFt'] <= median_ppsqft)).astype(int)
print(f"Good Investment distribution:\n{df['Good_Investment'].value_counts()}")

# --- Create Target 2: Future Price in 5 Years (Regression) ---
# Simple appreciation: 8% per year for 5 years
df['Future_Price_5Y'] = df['Price_in_Lakhs'] * (1.08 ** 5)

# --- Encode Categorical Columns ---
cat_cols = ['State', 'City', 'Locality', 'Property_Type', 'Furnished_Status',
            'Security', 'Facing', 'Owner_Type', 'Availability_Status',
            'Public_Transport_Accessibility', 'Parking_Space']

encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col + '_enc'] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# --- Select Features ---
feature_cols = ['BHK', 'Size_in_SqFt', 'Price_in_Lakhs', 'Price_per_SqFt',
                'Floor_No', 'Total_Floors', 'Age_of_Property', 'Nearby_Schools',
                'Nearby_Hospitals', 'Amenities_Count', 'Floor_Ratio',
                'State_enc', 'City_enc', 'Property_Type_enc',
                'Furnished_Status_enc', 'Security_enc',
                'Public_Transport_Accessibility_enc', 'Owner_Type_enc']

X = df[feature_cols]
y_class = df['Good_Investment']
y_reg = df['Future_Price_5Y']

# --- Scale Features ---
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save scaler and encoders
os.makedirs('models', exist_ok=True)
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(encoders, 'models/encoders.pkl')
joblib.dump(feature_cols, 'models/feature_cols.pkl')

# --- Train/Test Split ---
X_train, X_test, yc_train, yc_test = train_test_split(X_scaled, y_class, test_size=0.2, random_state=42)
_, _, yr_train, yr_test = train_test_split(X_scaled, y_reg, test_size=0.2, random_state=42)

print("\n✅ Preprocessing Done!")
print(f"Train size: {X_train.shape}, Test size: {X_test.shape}")

# Save processed data info
df[feature_cols + ['Good_Investment', 'Future_Price_5Y']].to_csv('processed_data.csv', index=False)
print("Saved: processed_data.csv")

# =============================================
# STEP 3 + 4: MODEL TRAINING WITH MLFLOW
# =============================================

mlflow.set_experiment("Real_Estate_Investment_Advisor")

# -----------------------------------------------
# CLASSIFICATION MODELS (Target: Good_Investment)
# -----------------------------------------------
print("\n--- Training Classification Models ---")

clf_models = {
    "Logistic_Regression": LogisticRegression(max_iter=500),
    "Decision_Tree_Clf": DecisionTreeClassifier(max_depth=10, random_state=42),
    "Random_Forest_Clf": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient_Boosting_Clf": GradientBoostingClassifier(n_estimators=100, random_state=42),
}

best_clf = None
best_clf_score = 0
best_clf_name = ""

for name, model in clf_models.items():
    with mlflow.start_run(run_name=name):
        model.fit(X_train, yc_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else y_pred

        acc = accuracy_score(yc_test, y_pred)
        prec = precision_score(yc_test, y_pred, zero_division=0)
        rec = recall_score(yc_test, y_pred, zero_division=0)
        f1 = f1_score(yc_test, y_pred, zero_division=0)
        auc = roc_auc_score(yc_test, y_prob)

        mlflow.log_param("model_type", name)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("roc_auc", auc)
        mlflow.sklearn.log_model(model, name)

        print(f"{name}: Acc={acc:.3f}, F1={f1:.3f}, AUC={auc:.3f}")

        if acc > best_clf_score:
            best_clf_score = acc
            best_clf = model
            best_clf_name = name

# Save best classification model
joblib.dump(best_clf, 'models/best_classifier.pkl')
print(f"\n✅ Best Classifier: {best_clf_name} (Accuracy: {best_clf_score:.3f})")

# -----------------------------------------------
# REGRESSION MODELS (Target: Future_Price_5Y)
# -----------------------------------------------
print("\n--- Training Regression Models ---")

reg_models = {
    "Linear_Regression": LinearRegression(),
    "Ridge_Regression": Ridge(alpha=1.0),
    "Decision_Tree_Reg": DecisionTreeRegressor(max_depth=10, random_state=42),
    "Random_Forest_Reg": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient_Boosting_Reg": GradientBoostingRegressor(n_estimators=100, random_state=42),
}

best_reg = None
best_reg_score = float('inf')
best_reg_name = ""

for name, model in reg_models.items():
    with mlflow.start_run(run_name=name):
        model.fit(X_train, yr_train)
        y_pred = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(yr_test, y_pred))
        mae = mean_absolute_error(yr_test, y_pred)
        r2 = r2_score(yr_test, y_pred)

        mlflow.log_param("model_type", name)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)
        mlflow.sklearn.log_model(model, name)

        print(f"{name}: RMSE={rmse:.2f}, MAE={mae:.2f}, R2={r2:.3f}")

        if rmse < best_reg_score:
            best_reg_score = rmse
            best_reg = model
            best_reg_name = name

# Save best regression model
joblib.dump(best_reg, 'models/best_regressor.pkl')
print(f"\n✅ Best Regressor: {best_reg_name} (RMSE: {best_reg_score:.2f})")

print("\n🎉 All models trained and saved in 'models/' folder!")
print("Run MLflow UI with: mlflow ui")

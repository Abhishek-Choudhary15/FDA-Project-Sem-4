import pandas as pd
import joblib
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# -------------------------------
# CLEAN DATA FUNCTION
# -------------------------------
def clean_data(df):
    df = df.reset_index(drop=True)

    cols_to_drop = [
        'timestamp',
        'location_name',
        'aqi_category',
        'location_lat',
        'location_lon',
        'hour',
        'day',
        'month',
        'year',
        'day_of_week',
        'is_weekend'
    ]

    df = df.drop(columns=cols_to_drop, errors='ignore')

    X = df.drop('aqi', axis=1)

    # Convert all columns to numeric
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')

    # Remove invalid rows safely
    mask = X.notnull().all(axis=1)

    X = X[mask].reset_index(drop=True)
    y = df.loc[mask, 'aqi'].reset_index(drop=True)

    X = X.astype(float)

    return X, y


# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_csv('data/processed/cleaned_aqi_data.csv')

df['timestamp'] = pd.to_datetime(df['timestamp'])
df = df.sort_values(by='timestamp')

split_index = int(0.8 * len(df))

train_df = df.iloc[:split_index]
val_df = df.iloc[split_index:]

print(f"\nTrain size: {len(train_df)}")
print(f"Validation size: {len(val_df)}")


# -------------------------------
# PREPARE DATA
# -------------------------------
X_train, y_train = clean_data(train_df)
X_val, y_val = clean_data(val_df)

# Align columns
X_val = X_val[X_train.columns]

print("\nTraining Columns:\n", X_train.columns)


# -------------------------------
# ADVANCED XGBOOST MODEL
# -------------------------------
model = XGBRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=1,
    reg_lambda=1,
    n_jobs=-1,
    random_state=42
)

print("\nTraining model...")
model.fit(X_train, y_train)


# -------------------------------
# EVALUATE MODEL
# -------------------------------
preds = model.predict(X_val)

mae = mean_absolute_error(y_val, preds)
r2 = r2_score(y_val, preds)

print("\nModel Performance:")
print("MAE:", mae)
print("R2 Score:", r2)


# -------------------------------
# SAVE FEATURE IMPORTANCE (NO FREEZE)
# -------------------------------
importance = model.feature_importances_
features = X_train.columns

plt.figure(figsize=(8, 5))
plt.barh(features, importance)
plt.title("Feature Importance (Balanced Model)")
plt.xlabel("Importance")
plt.ylabel("Features")

plt.savefig('models/feature_importance.png')
plt.close()

print("Feature importance saved successfully!")


# -------------------------------
# SAVE MODEL
# -------------------------------
joblib.dump(model, 'models/aqi_model.pkl')

print("\nModel saved successfully!")
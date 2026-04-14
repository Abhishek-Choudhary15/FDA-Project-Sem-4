import os
import pandas as pd

# === file paths ===
input_file = "raw_data/processed_aqi_data.csv"  
output_file = "cleaned_data/cleaned_aqi_data.csv"

# create output folder if it does not exist
os.makedirs("cleaned_data", exist_ok=True)

# load raw data
df = pd.read_csv(input_file)

print("Original shape:", df.shape)
print("\nOriginal columns:")
print(df.columns.tolist())

# standardize column names first
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# remove duplicate rows
df = df.drop_duplicates()

# convert timestamp if present
if "timestamp" in df.columns:
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])

# remove rows missing important pollution columns if they exist
important_cols = ["aqi", "pm25", "pm10", "no2", "so2", "co", "o3"]
existing_cols = [col for col in important_cols if col in df.columns]

if existing_cols:
    df = df.dropna(subset=existing_cols)

# optional: sort by timestamp if available
if "timestamp" in df.columns:
    df = df.sort_values("timestamp")

# save cleaned file
df.to_csv(output_file, index=False)

print("\nCleaning complete.")
print("Cleaned shape:", df.shape)
print(f"Cleaned file saved to: {output_file}")

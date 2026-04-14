import pandas as pd

df = pd.read_csv("cleaned_data/cleaned_aqi_data.csv")

print("Shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicates:", df.duplicated().sum())

print("\nData types:")
print(df.dtypes)

print("\nBasic stats:")
print(df.describe())
raw = pd.read_csv("raw_data/processed_aqi_data.csv")
clean = pd.read_csv("cleaned_data/cleaned_aqi_data.csv")

print("Rows removed:", len(raw) - len(clean))
print("Before cleaning:", len(raw))
print("After cleaning:", df.shape[0])
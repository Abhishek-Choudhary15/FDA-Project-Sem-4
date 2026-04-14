import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv('data/processed/cleaned_aqi_data.csv')

# Basic info
print("Shape:", df.shape)
print(df.info())
print(df.describe())

# Missing values
print("\nMissing values:\n", df.isnull().sum())

# Correlation heatmap (only numeric columns)
numeric_df = df.select_dtypes(include=['number'])

plt.figure(figsize=(10,8))
sns.heatmap(numeric_df.corr(), annot=True)
plt.title("Correlation Heatmap")
plt.show()

# AQI distribution
df['aqi'].hist()
plt.title("AQI Distribution")
plt.show()
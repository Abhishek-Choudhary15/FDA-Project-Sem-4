import pandas as pd

# load data
df = pd.read_csv("cleaned_data/cleaned_aqi_data.csv")

# convert timestamp
df["timestamp"] = pd.to_datetime(df["timestamp"])

# sort
df = df.sort_values("timestamp")

print("Total rows:", len(df))

# split sizes
train_size = int(0.7 * len(df))
val_size = int(0.15 * len(df))

# ✅ FIRST create splits
train = df.iloc[:train_size]
validation = df.iloc[train_size:train_size + val_size]
test = df.iloc[train_size + val_size:]

# ✅ THEN fix overlap
validation = validation[validation["timestamp"] > train["timestamp"].max()]
test = test[test["timestamp"] > validation["timestamp"].max()]

# print shapes
print("\nTrain shape:", train.shape)
print("Validation shape:", validation.shape)
print("Test shape:", test.shape)

# save
train.to_csv("cleaned_data/train.csv", index=False)
validation.to_csv("cleaned_data/validation.csv", index=False)
test.to_csv("cleaned_data/test.csv", index=False)

# check time order
print("\nTrain last date:", train["timestamp"].max())
print("Validation first date:", validation["timestamp"].min())

print("\nValidation last date:", validation["timestamp"].max())
print("Test first date:", test["timestamp"].min())
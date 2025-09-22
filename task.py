from sklearn.datasets import load_iris
import pandas as pd
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

iris = load_iris()

X = iris.data
y = iris.target

df = pd.DataFrame(X, columns=iris.feature_names)

df['target'] = y
print("\nFirst 5 rows:")
print(df.head())

print("\nDataFrame info:")
print(df.info())

print("\nMissing values per column:")
print(df.isnull().sum())

missing_values = df.isnull().sum()
if missing_values.sum() == 0:
    print("\nNo missing values found in the dataset.")

print("\nColumn data types:")
print(df.dtypes)

numerical_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
numerical_cols.remove('target')

scaler = StandardScaler()
scaled_data = scaler.fit_transform(df[numerical_cols])
df[numerical_cols] = scaled_data

print("\nFirst 5 rows after scaling:")
print(df.head())

numerical_cols = df.select_dtypes(include=['float64']).columns.tolist()

fig, axes = plt.subplots(nrows=1, ncols=len(numerical_cols), figsize=(15, 5))
for i, col in enumerate(numerical_cols):
    sns.boxplot(y=df[col], ax=axes[i])
    axes[i].set_title(col)
plt.tight_layout()
plt.show()

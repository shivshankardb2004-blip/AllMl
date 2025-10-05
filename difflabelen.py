import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Load dataset
dataset = pd.read_csv('50_Startups.csv')

# Separate independent (X) and dependent (Y) variables
X = dataset.iloc[:, :-1].values
Y = dataset.iloc[:, -1].values

print('Shivshankar Sahu TYIT39\n')

# Handle missing values (if any)
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
imputer.fit(X[:, 1:3])
X[:, 1:3] = imputer.transform(X[:, 1:3])

print("After handling missing values:\n", X, '\n')

# Encode the 'State' column (first column) using OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
ct = ColumnTransformer(
    transformers=[('encoder', OneHotEncoder(), [3])],  # Column index 3 is 'State'
    remainder='passthrough'
)
X = np.array(ct.fit_transform(X))

print("After OneHotEncoding:\n", X, '\n')

# Encode dependent variable (Y) — only if it's categorical
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
Y = le.fit_transform(Y)

print("Encoded Y values:\n", Y, '\n')

# Split dataset into training and testing sets
from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.3, random_state=1
)

print("Training set (X_train):\n", X_train, '\n')
print("Test set (X_test):\n", X_test, '\n')
print("Training labels (Y_train):\n", Y_train, '\n')
print("Test labels (Y_test):\n", Y_test, '\n')

# Feature scaling (excluding one-hot encoded columns)
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train[:, 3:] = sc.fit_transform(X_train[:, 3:])
X_test[:, 3:] = sc.transform(X_test[:, 3:])

print("Scaled X_train:\n", X_train, '\n')
print("Scaled X_test:\n", X_test, '\n')

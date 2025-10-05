import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
data_set = pd.read_csv('50_comp.csv')
X = data_set.iloc[:, :-1].values   # all columns except last
y = data_set.iloc[:, -1].values    # last column as target

# Encode categorical data (assume column 3 is 'State' or similar)
labelencoder_X = LabelEncoder()
X[:, 3] = labelencoder_X.fit_transform(X[:, 3])

# OneHotEncoding for categorical column
ct = ColumnTransformer(
    [('one_hot_encoder', OneHotEncoder(), [3])],
    remainder='passthrough'
)
X = np.array(ct.fit_transform(X))

# Avoid dummy variable trap by removing one dummy column
X = X[:, 1:]

# Split dataset into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

# Train Linear Regression model
regressor = LinearRegression()
regressor.fit(X_train, y_train)

# Predict test set results
y_pred = regressor.predict(X_test)

# Display model performance
print("Shivshankar Sahu TYIT39")
print("Train score:", regressor.score(X_train, y_train))
print("Test score:", regressor.score(X_test, y_test))

# Optional: Visual comparison of actual vs predicted values
plt.scatter(range(len(y_test)), y_test, color='purple', label='Actual')
plt.scatter(range(len(y_pred)), y_pred, color='green', label='Predicted')
plt.title('Multiple Linear Regression Results\nShivshankar Sahu TYIT39')
plt.xlabel('Sample Index')
plt.ylabel('Target Value')
plt.legend()
plt.show()

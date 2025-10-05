import numpy as np 
import matplotlib.pyplot as mtp 
import pandas as pd 
data_set = pd.read_csv('50_Startups.csv') 
x = data_set.iloc[:, :-1].values 
y = data_set.iloc[:, 4].values 
from sklearn.preprocessing import LabelEncoder, OneHotEncoder 
labelencoder_x = LabelEncoder() 
x[:, 3] = labelencoder_x.fit_transform(x[:, 3]) 
# Updated OneHotEncoder usage (old 'categorical_features' is deprecated) 
from sklearn.compose import ColumnTransformer 
ct = ColumnTransformer( 
[('one_hot_encoder', OneHotEncoder(), [3])], 
remainder='passthrough' 
) 
x = ct.fit_transform(x) 
# Optional: remove one dummy column to avoid dummy variable trap 
x = x[:, 1:] 
from sklearn.model_selection import train_test_split 
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0) 
from sklearn.linear_model import LinearRegression 
regressor = LinearRegression() 
regressor.fit(x_train, y_train) 
y_pred = regressor.predict(x_test) 
print('Train score:', regressor.score(x_train, y_train)) 
print('Test score:', regressor.score(x_test, y_test)) 

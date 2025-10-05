import numpy as np 
import pandas as pd 
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report 
data = {'Age': [22, 25, 47, 52, 46, 56, 55, 60, 38, 40], 'Salary': [20000, 22000, 50000, 52000, 48000, 
60000, 62000, 80000, 42000, 44000], 'Purchased': [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]} 
df = pd.DataFrame(data) 
X = df[['Age', 'Salary']] 
y = df['Purchased'] 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42) 
model = LogisticRegression() 
model.fit(X_train, y_train) 
y_pred = model.predict(X_test) 
print("Accuracy:", accuracy_score(y_test, y_pred)) 
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred)) 
print("Classification Report:\n", classification_report(y_test, y_pred)) 
new_data = pd.DataFrame([[30, 30000]], columns=['Age', 'Salary']) 
prediction = model.predict(new_data) 
print("Prediction for new data:", "purchased" if prediction[0] == [1] else "Not Purchased") 

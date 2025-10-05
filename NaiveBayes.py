# Import libraries
import numpy as np
import matplotlib.pyplot as mtp
import pandas as pd

# Load dataset
dataset = pd.read_csv('User_Data.csv')
x = dataset.iloc[:, [2, 3]].values
y = dataset.iloc[:, 4].values

# Split dataset into training and test sets
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=0)

# Feature scaling
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
x_train = sc.fit_transform(x_train)
x_test = sc.transform(x_test)

# Train the Naive Bayes Classifier
from sklearn.naive_bayes import GaussianNB
classifier = GaussianNB()
classifier.fit(x_train, y_train)

# Predict the test set results
y_pred = classifier.predict(x_test)

# Confusion matrix
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

# Visualising the Training set results
from matplotlib.colors import ListedColormap
x_set, y_set = x_train, y_train
X1, X2 = np.meshgrid(
    np.arange(start=x_set[:, 0].min() - 1, stop=x_set[:, 0].max() + 1, step=0.01),
    np.arange(start=x_set[:, 1].min() - 1, stop=x_set[:, 1].max() + 1, step=0.01)
)

mtp.contourf(
    X1, X2,
    classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
    alpha=0.75, cmap=ListedColormap(('purple', 'green'))
)
mtp.xlim(X1.min(), X1.max())
mtp.ylim(X2.min(), X2.max())

for i, j in enumerate(np.unique(y_set)):
    mtp.scatter(
        x_set[y_set == j, 0], x_set[y_set == j, 1],
        color=ListedColormap(('purple', 'green'))(i), label=j
    )

mtp.title('Naive Bayes (Training Set)\nMayuresh Morye TYIT30')
mtp.xlabel('Age (Scaled)')
mtp.ylabel('Estimated Salary (Scaled)')
mtp.legend()
mtp.show()

# Visualising the Test set results
x_set, y_set = x_test, y_test
X1, X2 = np.meshgrid(
    np.arange(start=x_set[:, 0].min() - 1, stop=x_set[:, 0].max() + 1, step=0.01),
    np.arange(start=x_set[:, 1].min() - 1, stop=x_set[:, 1].max() + 1, step=0.01)
)

mtp.contourf(
    X1, X2,
    classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
    alpha=0.75, cmap=ListedColormap(('purple', 'green'))
)
mtp.xlim(X1.min(), X1.max())
mtp.ylim(X2.min(), X2.max())

for i, j in enumerate(np.unique(y_set)):
    mtp.scatter(
        x_set[y_set == j, 0], x_set[y_set == j, 1],
        color=ListedColormap(('purple', 'green'))(i), label=j
    )

mtp.title('Naive Bayes (Test Set)\nMayuresh Morye TYIT30')
mtp.xlabel('Age (Scaled)')
mtp.ylabel('Estimated Salary (Scaled)')
mtp.legend()
mtp.show()

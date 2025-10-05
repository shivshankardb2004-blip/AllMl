# Importing libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Loading dataset
data_set = pd.read_csv("User_Data.csv")
x = data_set.iloc[:, [2, 3]].values
y = data_set.iloc[:, 4].values

# Splitting dataset into training and test sets
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.25, random_state=0
)

# Feature scaling
from sklearn.preprocessing import StandardScaler
st_x = StandardScaler()
x_train = st_x.fit_transform(x_train)
x_test = st_x.transform(x_test)

# Training the K-NN classifier
from sklearn.neighbors import KNeighborsClassifier
classifier = KNeighborsClassifier(n_neighbors=5, metric='minkowski', p=2)
classifier.fit(x_train, y_train)

# Predicting test set results
y_pred = classifier.predict(x_test)

# Making confusion matrix
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)
print("Shivshankar Sahu TYIT39")
print("Confusion Matrix:\n", cm)

# Visualizing the training set results
from matplotlib.colors import ListedColormap
cmap = ListedColormap(('purple', 'green'))

x_set, y_set = x_train, y_train
x1, x2 = np.meshgrid(
    np.arange(start=x_set[:, 0].min() - 1, stop=x_set[:, 0].max() + 1, step=0.05),
    np.arange(start=x_set[:, 1].min() - 1, stop=x_set[:, 1].max() + 1, step=0.05)
)

plt.contourf(
    x1, x2,
    classifier.predict(np.c_[x1.ravel(), x2.ravel()]).reshape(x1.shape),
    alpha=0.75, cmap=cmap
)
plt.xlim(x1.min(), x1.max())
plt.ylim(x2.min(), x2.max())

for i, j in enumerate(np.unique(y_set)):
    plt.scatter(x_set[y_set == j, 0], x_set[y_set == j, 1],
                color=cmap(i), label=f"Class {j}")

plt.title('K-NN Algorithm (Training set)\nShivshankar Sahu TYIT39')
plt.xlabel('Age (scaled)')
plt.ylabel('Estimated Salary (scaled)')
plt.legend()
plt.show()

# Visualizing the test set results
x_set, y_set = x_test, y_test
x1, x2 = np.meshgrid(
    np.arange(start=x_set[:, 0].min() - 1, stop=x_set[:, 0].max() + 1, step=0.05),
    np.arange(start=x_set[:, 1].min() - 1, stop=x_set[:, 1].max() + 1, step=0.05)
)

plt.contourf(
    x1, x2,
    classifier.predict(np.c_[x1.ravel(), x2.ravel()]).reshape(x1.shape),
    alpha=0.75, cmap=cmap
)
plt.xlim(x1.min(), x1.max())
plt.ylim(x2.min(), x2.max())

for i, j in enumerate(np.unique(y_set)):
    plt.scatter(x_set[y_set == j, 0], x_set[y_set == j, 1],
                color=cmap(i), label=f"Class {j}")

plt.title('K-NN Algorithm (Testing set)\nShivshankar Sahu TYIT39')
plt.xlabel('Age (scaled)')
plt.ylabel('Estimated Salary (scaled)')
plt.legend()
plt.show()

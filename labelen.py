import numpy as np
from sklearn import preprocessing

# Create label encoder
label_encoder = preprocessing.LabelEncoder()

# Input list of car brands
input_classes = ['suzuki', 'ford', 'suzuki', 'toyota', 'ford', 'bmw', 'maruti', 'rangerover', 'honda']

# Fit the label encoder
label_encoder.fit(input_classes)

print("\nClass mapping:")

# Display mapping
for i, item in enumerate(label_encoder.classes_):
    print(item, '-->', i)

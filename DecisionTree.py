import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import AdaBoostClassifier
import statsmodels.api as sm

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB  # or choose another suitable type
from sklearn.metrics import accuracy_score

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier

np.random.seed(2023)

all_merged = pd.read_csv('all_merged')

X = all_merged.drop(['Like'], axis=1)
y = all_merged['Like']


# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

dtree = DecisionTreeClassifier(random_state=42)
dtree.fit(X_train, y_train)

y_pred = dtree.predict(X_test)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

logreg = LogisticRegression(random_state=42)
logreg.fit(X_train_scaled, y_train)

# Evaluate the classifier
conf_matrix = confusion_matrix(y_test, y_pred)
TP = conf_matrix[0, 0]  # True Positives
TN = conf_matrix[1, 1]  # True Negatives
FP = conf_matrix[0, 1]  # False Positives
FN = conf_matrix[1, 0]  # False Negatives

# Calculate Sensitivity and Specificity
sensitivity = TP / (TP + FN) if (TP + FN) != 0 else 0
specificity = TN / (TN + FP) if (TN + FP) != 0 else 0

# Calculate Custom Accuracy
custom_accuracy = (sensitivity + specificity) / 2
print("Custom Accuracy:", custom_accuracy)
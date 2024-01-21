import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import AdaBoostClassifier
import statsmodels.api as sm

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.naive_bayes import GaussianNB  # or choose another suitable type
from sklearn.metrics import accuracy_score

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

np.random.seed(2023)

all_merged = pd.read_csv('all_merged')


X = all_merged.drop(['Like'], axis=1)
y = all_merged['Like']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# Initialize the Random Forest Classifier with a random state
rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)

# Train the classifier
rf_clf.fit(X_train, y_train)

# Make predictions
y_pred_rf = rf_clf.predict(X_test)

# Confusion matrix
conf_matrix_rf = confusion_matrix(y_test, y_pred_rf)

# Extracting True Positives, True Negatives, False Positives, False Negatives
TP = conf_matrix_rf[0, 0]
TN = conf_matrix_rf[1, 1]
FP = conf_matrix_rf[0, 1]
FN = conf_matrix_rf[1, 0]

# Calculate Sensitivity and Specificity
sensitivity = TP / (TP + FN) if (TP + FN) != 0 else 0
specificity = TN / (TN + FP) if (TN + FP) != 0 else 0

# Calculate Custom Accuracy
custom_accuracy_rf = (sensitivity + specificity) / 2
print("Custom Accuracy (Random Forest):", custom_accuracy_rf)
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



train_data = pd.read_csv('all_merged')  # Replace with your actual file path
test_data = pd.read_csv('all_merged_test')    # Replace with your actual file path


# Separate features and target in the training set
X_train = train_data.drop('Like', axis=1)
y_train = train_data['Like']

# Separate features and target in the test set
X_test = test_data.drop('Like', axis=1)

# Concatenate the training and test sets
#combined_data = pd.concat([X_train, X_test], ignore_index=True)

# Apply the same preprocessing steps to the combined data
# ...

# Train your model on the preprocessed training data
model = RandomForestClassifier()  # Replace with your preferred model
model.fit(X_train, y_train)

# Predict 'Like' column on the preprocessed test data
test_predictions = model.predict(X_test)

# Add the predicted 'Like' column to the test set
#test_data['Predicted_Like'] = test_predictions

# Now, test_data contains the original features, actual 'Like' column, and predicted 'Like' column
# You can save this data to a new CSV file or perform further analysis as needed
#test_predictions.to_csv('combined_test_results.csv', index=False)
print(test_predictions.head(10))


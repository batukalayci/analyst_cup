import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
import tensorflow as tf
from tensorflow.keras.models import Sequential  # Updated import
from tensorflow.keras import layers



# Rest of your code...


# Assuming 'all_merged' is your training dataset
# Assuming 'all_merged_test' is your test dataset
# Assuming 'Like' is the target column


# Separate features and target in the training data
X_train = all_merged.drop('Like', axis=1)
y_train = all_merged['Like']

# Separate features and target in the test data
X_test = all_merged_test.drop('Like', axis=1)

# Identify rows with NaN 'Like' values in the test set
missing_like_rows_test = all_merged_test['Like'].isnull()

# Preprocess the data (you can customize this based on your needs)
imputer = SimpleImputer(strategy='mean')
X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)

# Build a simple neural network model
model = keras.Sequential([
    layers.Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    layers.Dense(1, activation='sigmoid')  # Assuming binary classification, adjust for your problem
])

# Compile the model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
model.fit(X_train_scaled, y_train, epochs=10, batch_size=32, validation_split=0.2)

# Evaluate the model on the test set
test_predictions_proba = model.predict(X_test_scaled)
test_predictions = (test_predictions_proba > 0.5).astype(int).flatten()

# Fill NaN values in the test set with predicted values
all_merged_test.loc[missing_like_rows_test, 'Like'] = test_predictions

# Now, you have X_train, X_test, y_train, and the updated all_merged_test with predictions.
# If needed, you can save the updated all_merged_test to a new CSV file
all_merged_test.to_csv('all_merged_test_with_predictions.csv', index=False)

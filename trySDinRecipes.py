import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import stats
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
import statsmodels.api as sm

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier

reviews = pd.read_csv("reviews.csv")
requests = pd.read_csv("requests.csv")
recipes = pd.read_csv("recipes.csv")
diet = pd.read_csv("diet.csv")

trainingReviews = reviews.iloc[42814:140196]

# ----------------------------------------------------------------------------------------------------------------------------

# BINARY VARIABLES IN RECIPES

cal_threshold = 250
fat_threshold = 200
chol_threshold = 100
sod_threshold = 300
carbs_threshold = 30
fiber_threshold = 5
sugar_threshold = 20
prot_threshold = 40

recipes['isHighCalorie'] = (recipes['Calories'] > cal_threshold).astype(int)
recipes['isHighFat'] = (recipes['FatContent'] > fat_threshold).astype(int)
recipes['isHighCholesterol'] = (recipes['CholesterolContent'] > chol_threshold).astype(int)
recipes['isHighSodium'] = (recipes['SodiumContent'] > sod_threshold).astype(int)
recipes['isHighCarbs'] = (recipes['CarbohydrateContent'] > carbs_threshold).astype(int)
recipes['isHighFiber'] = (recipes['FiberContent'] > fiber_threshold).astype(int)
recipes['isHighSugar'] = (recipes['SugarContent'] > sugar_threshold).astype(int)
recipes['isHighProtein'] = (recipes['ProteinContent'] > prot_threshold).astype(int)


recipes['Calories'] = stats.zscore(recipes['Calories'])
recipes['ProteinContent'] = stats.zscore(recipes['ProteinContent'])
recipes['FatContent'] = stats.zscore(recipes['FatContent'])
recipes['SugarContent'] = stats.zscore(recipes['SugarContent'])
recipes['FiberContent'] = stats.zscore(recipes['FiberContent'])


# ----------------------------------------------------------------------------------------------------------------------------
# IN REVIEWS, CONVERT TRUE TO 1 AND FALSE TO 0.

trainingReviews = trainingReviews.copy()
trainingReviews["Like"] = trainingReviews["Like"].replace({True: 1, False: 0})
newTrainingReviews = trainingReviews

# -----------------------------------------------------------------------------------------------------------------------------
# CREATE A TOTAL TIME COLUMN IN RECIPES

recipes['TotalTime'] = recipes['CookTime'] + recipes['PrepTime']
desired_column_order = ['RecipeId', 'Name', 'TotalTime', 'RecipeCategory',
                        'RecipeIngredientQuantities', 'RecipeIngredientParts', 'Calories',
                        'FatContent', 'SaturatedFatContent', 'CholesterolContent',
                        'SodiumContent', 'CarbohydrateContent', 'FiberContent', 'SugarContent',
                        'ProteinContent', 'isHighCalorie',
                        'isHighFat', 'isHighCholesterol', 'isHighSodium', 'isHighCarbs',
                        'isHighFiber', 'isHighSugar', 'isHighProtein', 'RecipeServings', 'RecipeYield']
recipes = recipes[desired_column_order]
# -----------------------------------------------------------------------------------------------------------------------------
# DELETE NAME COLUMN IN RECIPES
recipes = recipes.drop(['Name'], axis=1)
recipes_copy = recipes.copy()
# -----------------------------------------------------------------------------------------------------------------------------
# STANDARIZE REQUESTS

requests['Time'] = requests['Time'].apply(lambda s: round(s, 0))
requests['Time'] = requests['Time'].astype(int)

requests['HighProtein'] = requests['HighProtein'].apply(lambda p: 0.5 if p == 'Indifferent' else 1.0)
requests['LowSugar'] = requests['LowSugar'].apply(lambda s: 0.5 if s == 'Indifferent' else 0.0)

requests['LowFat'] = requests['LowFat'].astype(float)
requests['HighFiber'] = requests['HighFiber'].astype(float)

# -----------------------------------------------------------------------------------------------------------------------------

# HANDLING NA VALUES

# delete RecipeYield column
recipes = recipes.drop(['RecipeYield'], axis=1)
# delete NA value in diet
diet.dropna(inplace=True) #do we want inplace?

#take average/median of RecipeServing

recipeServingsAvg = recipes['RecipeServings'].median()
recipeServingsAvg = recipeServingsAvg.round(2)
newRecipes = recipes
newRecipes['RecipeServings'].fillna(recipeServingsAvg, inplace=True)

#in Reviews delete Ratings Column
newTrainingReviews = newTrainingReviews.drop(['Rating'], axis=1)


# ----------------------------------------------------------------------------------------------------------------------------

# MERGING DATASETS

request_diet = pd.merge(requests, diet, on='AuthorId', how='left')

recipe_request_diet = pd.merge(request_diet, recipes, on='RecipeId', how='left')

all_merged = pd.merge(newTrainingReviews, recipe_request_diet, on=['AuthorId', 'RecipeId'], how='left')

all_merged.drop(['TestSetId'], axis=1, inplace=True)

all_merged.drop(['AuthorId', 'RecipeCategory', 'RecipeIngredientQuantities', 'RecipeIngredientParts', 'Diet'], axis=1, inplace=True)

requests['HighProtein'] = requests['HighProtein'].apply(lambda p: 0.5 if p == 'Indifferent' else 1.0)

all_merged['Calories'] = all_merged.apply(lambda i: -i['Calories'] if i['HighCalories'] == 0 else i['Calories'], axis=1)
all_merged['ProteinContent'] = all_merged.apply(lambda i: 0 if i['HighProtein'] == 0.5 else i['ProteinContent'], axis=1)
all_merged['FatContent'] = all_merged.apply(lambda i: -i['FatContent'] if i['LowFat'] == 1 else i['FatContent'], axis=1)
all_merged['SugarContent'] = all_merged.apply(lambda i: i['SugarContent'] if i['LowSugar'] == 0 else 0, axis=1)
all_merged['FiberContent'] = all_merged.apply(lambda i: -i['FiberContent'] if i['HighFiber'] == 0 else i['FiberContent'], axis=1)
all_merged['TimeDif'] = all_merged['Time'] - all_merged['TotalTime']

all_merged.to_csv('all_merged', sep=',')

# -----------------------------------------------------------------------------------------------------------------------------

# CREATING THE REQUESTRELEVANCE SCORE

#REQUEST RELEVANCE SCORE

columns_pairs = [('HighCalories', 'isHighCalorie'),
                 ('HighProtein', 'isHighProtein'),
                 ('LowFat', 'isHighFat'),
                 ('LowSugar', 'isHighSugar'),
                 ('HighFiber', 'isHighFiber')]

# Function to calculate relevance score
def calculate_relevance_score(row):
    matches = sum(row[col] == row[is_col] for col, is_col in columns_pairs)  # Use the correct column names from columns_pairs
    total_pairs = len(columns_pairs)
    return (matches / total_pairs) * 1000 if total_pairs > 0 else 0

# Calculate the score for each row
all_merged['request_relevance_score'] = all_merged.apply(calculate_relevance_score, axis=1)

# -----------------------------------------------------------------------------------------------------------------------------

numerical_cols = ['Time', 'Age', 'TotalTime',
       'SaturatedFatContent', 'CholesterolContent', 'SodiumContent',
       'CarbohydrateContent', 'RecipeServings']

all_merged = all_merged[(all_merged[numerical_cols].apply(stats.zscore).abs() <= 3.5).all(axis=1)]

testReviews = reviews.iloc[:42814]

# all_merged_copy = all_merged.copy()
#
# X = all_merged_copy.drop(['Like'], axis=1)
# y = all_merged['Like']
#
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=81)
#
# ada_clf = AdaBoostClassifier(n_estimators=100, random_state=27)
#
# ada_clf.fit(X_train, y_train)

# ----------------------------------------------------------------------------------------------------------------------------
# IN REVIEWS, CONVERT TRUE TO 1 AND FALSE TO 0.

testReviews = testReviews.copy()
testReviews["Like"] = testReviews["Like"].replace({True: 1, False: 0})
newTestReviews = testReviews

# -----------------------------------------------------------------------------------------------------------------------------

# HANDLING NA VALUES

recipes_copy = recipes_copy.drop(['RecipeYield'], axis=1)
diet.dropna(inplace=True) #do we want inplace?

#take average/median of RecipeServing

recipeServingsAvg = recipes_copy['RecipeServings'].median()
recipeServingsAvg = recipeServingsAvg.round(2)
newRecipes_copy = recipes_copy
newRecipes_copy['RecipeServings'].fillna(recipeServingsAvg, inplace=True)

#in Reviews delete Ratings Column
newTestReviews = newTestReviews.drop(['Rating'], axis=1)

# ----------------------------------------------------------------------------------------------------------------------------

# MERGING DATASETS

request_diet = pd.merge(requests, diet, on='AuthorId', how='left')

recipe_request_diet = pd.merge(request_diet, recipes_copy, on='RecipeId', how='left')

all_merged_test = pd.merge(newTestReviews, recipe_request_diet, on=['AuthorId', 'RecipeId'], how='left')

all_merged_test.drop(['TestSetId'], axis=1, inplace=True)

all_merged_test.drop(['AuthorId', 'RecipeCategory', 'RecipeIngredientQuantities', 'RecipeIngredientParts', 'Diet'], axis=1, inplace=True)

# -----------------------------------------------------------------------------------------------------------------------------

# CREATING THE REQUESTRELEVANCE SCORE

columns_pairs = [('HighCalories', 'isHighCalorie'),
                 ('HighProtein', 'isHighProtein'),
                 ('LowFat', 'isHighFat'),
                 ('LowSugar', 'isHighSugar'),
                 ('HighFiber', 'isHighFiber')]

def calculate_relevance_score(row):
    matches = sum(row[col] == row[is_col] for col, is_col in columns_pairs)  # Use the correct column names from columns_pairs
    total_pairs = len(columns_pairs)
    return (matches / total_pairs) * 1000 if total_pairs > 0 else 0

all_merged_test['request_relevance_score'] = all_merged_test.apply(calculate_relevance_score, axis=1)



# -----------------------------------------------------------------------------------------------------------------------------

#
# if 'Like' in all_merged_test.columns:
#     all_merged_test = all_merged_test.drop(['Like'], axis=1)
#
# test_predictions = ada_clf.predict(all_merged_test)
#
# id_column = range(1, len(test_predictions) + 1)
#
# prediction_dataset = pd.DataFrame({
#     'id': id_column,
#     'prediction': test_predictions
# })
#
# prediction_dataset.set_index('id', inplace=True)
#
# num_rows = len(all_merged_test)
#
# print(num_rows)
#
# #prediction_dataset.to_csv('PREDICTION')
#
# #prediction_dataset.to_csv('~/Desktop/PREDICTION.csv', index=True)

np.random.seed(2023)

all_merged_copy = all_merged.copy()

X = all_merged_copy.drop(['Like'], axis=1)

print(X.columns)

X = X.drop(['RecipeId', 'Time', 'TotalTime', 'HighCalories', 'HighProtein', 'LowFat', 'LowSugar',
       'HighFiber', 'SaturatedFatContent', 'CholesterolContent', 'SodiumContent',
       'CarbohydrateContent', 'isHighCalorie', 'isHighFat', 'isHighCholesterol', 'isHighSodium',
       'isHighCarbs', 'isHighFiber', 'isHighSugar', 'isHighProtein',
       'RecipeServings', 'request_relevance_score'], axis=1)

print(X.columns)

# corr = X.corr()
#
# plt.figure(figsize=(12, 10))  # You can adjust the size of the figure
# sns.heatmap(corr,
#             annot=True,      # This will write the correlation values in each cell
#             cmap='coolwarm', # Color scheme can be altered; 'coolwarm' is a good choice for correlation
#             vmin=-1, vmax=1, # Set the range of values to be displayed
#             fmt=".2f",       # Format for the annotations
#             linewidths=.5)   # Space between cells
#
# plt.show()

y = all_merged['Like']

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=2023)

# Initialize AdaBoost Classifier with specified parameters
ada_clf = AdaBoostClassifier(n_estimators=100, random_state=2023)

# Train the classifier
ada_clf.fit(X_train, y_train)

# Make predictions
y_pred = ada_clf.predict(X_test)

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

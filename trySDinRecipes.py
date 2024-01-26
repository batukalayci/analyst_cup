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
                        'ProteinContent', 'RecipeServings', 'RecipeYield']
recipes = recipes[desired_column_order]

recipes['Calories'] = recipes.apply(lambda i: -i['Calories'] if i['HighCalories'] == 0 else i['Calories'], axis=1)
recipes['ProteinContent'] = recipes.apply(lambda i: 0 if i['HighProtein'] == 0.5 else i['ProteinContent'], axis=1)
recipes['FatContent'] = recipes.apply(lambda i: -i['FatContent'] if i['LowFat'] == 1 else i['FatContent'], axis=1)
recipes['SugarContent'] = recipes.apply(lambda i: i['SugarContent'] if i['LowSugar'] == 0 else 0, axis=1)
recipes['FiberContent'] = recipes.apply(lambda i: -i['FiberContent'] if i['HighFiber'] == 0 else i['FiberContent'],
                                        axis=1)
recipes['TimeDif'] = recipes['Time'] - recipes['TotalTime']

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
diet.dropna(inplace=True)  # do we want inplace?

# take average/median of RecipeServing

recipeServingsAvg = recipes['RecipeServings'].median()
recipeServingsAvg = recipeServingsAvg.round(2)
newRecipes = recipes
newRecipes['RecipeServings'].fillna(recipeServingsAvg, inplace=True)

# in Reviews delete Ratings Column
newTrainingReviews = newTrainingReviews.drop(['Rating'], axis=1)

# ----------------------------------------------------------------------------------------------------------------------------

# MERGING DATASETS

request_diet = pd.merge(requests, diet, on='AuthorId', how='left')

recipe_request_diet = pd.merge(request_diet, recipes, on='RecipeId', how='left')

all_merged = pd.merge(newTrainingReviews, recipe_request_diet, on=['AuthorId', 'RecipeId'], how='left')

all_merged.drop(['TestSetId'], axis=1, inplace=True)

all_merged.drop(['AuthorId', 'RecipeCategory', 'RecipeIngredientQuantities', 'RecipeIngredientParts', 'Diet'], axis=1,
                inplace=True)

requests['HighProtein'] = requests['HighProtein'].apply(lambda p: 0.5 if p == 'Indifferent' else 1.0)

all_merged.to_csv('all_merged', sep=',')

# -----------------------------------------------------------------------------------------------------------------------------

testReviews = reviews.iloc[:42814]

# ----------------------------------------------------------------------------------------------------------------------------
# IN REVIEWS, CONVERT TRUE TO 1 AND FALSE TO 0.

testReviews = testReviews.copy()
testReviews["Like"] = testReviews["Like"].replace({True: 1, False: 0})
newTestReviews = testReviews

# -----------------------------------------------------------------------------------------------------------------------------

# HANDLING NA VALUES

recipes_copy = recipes_copy.drop(['RecipeYield'], axis=1)
diet.dropna(inplace=True)  # do we want inplace?

# take average/median of RecipeServing

recipeServingsAvg = recipes_copy['RecipeServings'].median()
recipeServingsAvg = recipeServingsAvg.round(2)
newRecipes_copy = recipes_copy
newRecipes_copy['RecipeServings'].fillna(recipeServingsAvg, inplace=True)

# in Reviews delete Ratings Column
newTestReviews = newTestReviews.drop(['Rating'], axis=1)

# ----------------------------------------------------------------------------------------------------------------------------

# MERGING DATASETS

request_diet = pd.merge(requests, diet, on='AuthorId', how='left')

recipe_request_diet = pd.merge(request_diet, recipes_copy, on='RecipeId', how='left')

all_merged_test = pd.merge(newTestReviews, recipe_request_diet, on=['AuthorId', 'RecipeId'], how='left')

all_merged_test.drop(['TestSetId'], axis=1, inplace=True)

all_merged_test.drop(['AuthorId', 'RecipeCategory', 'RecipeIngredientQuantities', 'RecipeIngredientParts', 'Diet'],
                     axis=1, inplace=True)

# -----------------------------------------------------------------------------------------------------------------------------

all_merged = all_merged.drop(['RecipeId', 'Time', 'TotalTime', 'HighCalories', 'HighProtein', 'LowFat', 'LowSugar',
                              'HighFiber', 'SaturatedFatContent', 'CholesterolContent', 'SodiumContent',
                              'CarbohydrateContent', 'RecipeServings'], axis=1)

all_merged_test = all_merged_test.drop(
    ['RecipeId', 'Time', 'TotalTime', 'HighCalories', 'HighProtein', 'LowFat', 'LowSugar',
     'HighFiber', 'SaturatedFatContent', 'CholesterolContent', 'SodiumContent',
     'CarbohydrateContent', 'RecipeServings'], axis=1)

all_merged_copy = all_merged.copy()

X_train = all_merged_copy.drop(['Like'], axis=1)
y_train = all_merged['Like']

ada_clf = AdaBoostClassifier(n_estimators=100, random_state=27)

ada_clf.fit(X_train, y_train)

if 'Like' in all_merged_test.columns:
    all_merged_test = all_merged_test.drop(['Like'], axis=1)

test_predictions = ada_clf.predict(all_merged_test)

id_column = range(1, len(test_predictions) + 1)

prediction_dataset = pd.DataFrame({
    'id': id_column,
    'prediction': test_predictions
})

prediction_dataset.set_index('id', inplace=True)

num_rows = len(all_merged_test)

print(num_rows)

# prediction_dataset.to_csv('PREDICTION')

prediction_dataset.to_csv('~/Desktop/PREDICTION.csv', index=True)

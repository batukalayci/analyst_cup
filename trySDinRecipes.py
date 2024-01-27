import pandas as pd

from scipy.stats import zscore

from sklearn.model_selection import train_test_split, cross_val_score

from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, StackingClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# ----------------------------------------------------------------------------------------------------------------------------

reviews = pd.read_csv("reviews.csv")
requests = pd.read_csv("requests.csv")
recipes = pd.read_csv("recipes.csv")
diet = pd.read_csv("diet.csv")

trainingReviews = reviews

# ----------------------------------------------------------------------------------------------------------------------------

recipes['Calories'] = zscore(recipes['Calories'])
recipes['ProteinContent'] = zscore(recipes['ProteinContent'])
recipes['FatContent'] = zscore(recipes['FatContent'])
recipes['SugarContent'] = zscore(recipes['SugarContent'])
recipes['FiberContent'] = zscore(recipes['FiberContent'])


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

all_merged = all_merged[(abs(all_merged['Calories']) <= 3) &
                        (abs(all_merged['ProteinContent']) <= 3) &
                        (abs(all_merged['FatContent']) <= 3) &
                        (abs(all_merged['SugarContent']) <= 3) &
                        (abs(all_merged['FiberContent']) <= 3)]

all_merged['Calories'] = all_merged.apply(lambda i: -i['Calories'] if i['HighCalories'] == 0 else i['Calories'], axis=1)
all_merged['ProteinContent'] = all_merged.apply(lambda i: 0 if i['HighProtein'] == 0.5 else i['ProteinContent'], axis=1)
all_merged['FatContent'] = all_merged.apply(lambda i: -i['FatContent'] if i['LowFat'] == 1 else i['FatContent'], axis=1)
all_merged['SugarContent'] = all_merged.apply(lambda i: i['SugarContent'] if i['LowSugar'] == 0 else 0, axis=1)
all_merged['FiberContent'] = all_merged.apply(
    lambda i: -i['FiberContent'] if i['HighFiber'] == 0 else i['FiberContent'], axis=1)
all_merged['TimeDif'] = all_merged['Time'] - all_merged['TotalTime']

all_merged.iloc[:5000].to_csv('just_to_check', sep=',')

all_merged = all_merged.drop(['RecipeId', 'Time', 'TotalTime', 'HighCalories', 'HighProtein', 'LowFat', 'LowSugar',
                              'HighFiber', 'SaturatedFatContent', 'CholesterolContent', 'SodiumContent',
                              'CarbohydrateContent', 'RecipeServings'], axis=1)

# -----------------------------------------------------------------------------------------------------------------------------

test = all_merged[all_merged['Like'].isna()]
training = all_merged[all_merged['Like'].notna()]



# ------------------------------------------------------------------------------------------------------

training_copy = training.copy()
#
X_train = training_copy.drop(['Like'], axis=1)
y_train = training['Like'].astype(int)

# rfc = AdaBoostClassifier(n_estimators=100, random_state=27)
# model = RandomForestClassifier(random_state=27)
#
# model.fit(X_train, y_train)
#
# if 'Like' in test.columns:
#     test = test.drop(['Like'], axis=1)
#
# test_predictions = model.predict(test)
#
# id_column = range(1, len(test_predictions) + 1)
#
# prediction_dataset = pd.DataFrame({
#     'id': id_column,
#     'prediction': test_predictions
# })
#
# print(sum(test_predictions))
#
# prediction_dataset.set_index('id', inplace=True)
#
# prediction_dataset.to_csv('~/Desktop/PREDICTION.csv', index=True)

base_models = [
    ('dt', DecisionTreeClassifier()),
    ('rf', RandomForestClassifier()),
    ('gb', GradientBoostingClassifier())
]
# Define a meta-model
meta_model = LogisticRegression()

# Create the stacking model
stacking_model = StackingClassifier(estimators=base_models, final_estimator=meta_model)

# Fit the model
stacking_model.fit(X_train, y_train)

if 'Like' in test.columns:
    test = test.drop(['Like'], axis=1)

test_predictions = stacking_model.predict(test)

id_column = range(1, len(test_predictions) + 1)

prediction_dataset = pd.DataFrame({
    'id': id_column,
    'prediction': test_predictions
})


prediction_dataset.set_index('id', inplace=True)

prediction_dataset.to_csv('~/Desktop/PREDICTION.csv', index=True)
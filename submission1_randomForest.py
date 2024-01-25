import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import stats
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
import statsmodels.api as sm
import joblib
from sklearn.model_selection import train_test_split



from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.naive_bayes import GaussianNB  # or choose another suitable type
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

#'ProteinContent', 'Time', 'CarbohydrateContent'




# -----------------------------------------------------------------------------------------------------------------------------

# CREATING THE REQUESTRELEVANCE SCORE

#REQUEST RELEVANCE SCORE

columns_pairs = [('HighCalories', 'isHighCalorie'),  # Align HighCalories from requests with isHighCalorie from recipes
                 ('HighProtein', 'isHighProtein'),   # Align HighProtein from requests with isHighProtein from recipes
                 ('LowFat', 'isHighFat'),            # Align LowFat from requests with isHighFat from recipes
                 ('LowSugar', 'isHighSugar'),        # Align LowSugar from requests with isHighSugar from recipes
                 ('HighFiber', 'isHighFiber')]       # Align HighFiber from requests with isHighFiber from recipes

# Function to calculate relevance score
def calculate_relevance_score(row):
    matches = sum(row[col] == row[is_col] for col, is_col in columns_pairs)  # Use the correct column names from columns_pairs
    total_pairs = len(columns_pairs)
    return (matches / total_pairs) * 1000 if total_pairs > 0 else 0

# Calculate the score for each row
all_merged['request_relevance_score'] = all_merged.apply(calculate_relevance_score, axis=1)



corr = all_merged.corr()

plt.figure(figsize=(12, 10))  # You can adjust the size of the figure
sns.heatmap(corr,
            annot=True,      # This will write the correlation values in each cell
            cmap='coolwarm', # Color scheme can be altered; 'coolwarm' is a good choice for correlation
            vmin=-1, vmax=1, # Set the range of values to be displayed
            fmt=".2f",       # Format for the annotations
            linewidths=.5)   # Space between cells

#plt.show()

# -----------------------------------------------------------------------------------------------------------------------------

numerical_cols = ['Time', 'Age', 'TotalTime', 'Calories', 'FatContent',
       'SaturatedFatContent', 'CholesterolContent', 'SodiumContent',
       'CarbohydrateContent', 'FiberContent', 'SugarContent', 'ProteinContent',
       'RecipeServings']

all_merged = all_merged[(all_merged[numerical_cols].apply(stats.zscore).abs() <= 3.5).all(axis=1)]

#all_merged.to_csv('all_merged', sep=',')

# -----------------------------------------------------------------------------------------------------------------------------

#testReviews = reviews.iloc[0:42815]
#testReviews.drop(['Rating', 'AuthorId'], axis=1, inplace = True)
#model = joblib.load()
#print(testReviews.head(10))
###
submission = pd.read_csv('all_merged.csv')
print(submission(['Like']))



# Load your training set and test set
train_data = pd.read_csv('all_merged.csv')  # Replace with your actual file path
test_data = pd.read_csv('all_merged_test.csv')    # Replace with your actual file path


# Separate features and target in the training set
X_train = train_data.drop('Like', axis=1)
y_train = train_data['Like']

# Separate features and target in the test set
X_test = test_data.drop('Like', axis=1)

# Concatenate the training and test sets
combined_data = pd.concat([X_train, X_test], ignore_index=True)

# Apply the same preprocessing steps to the combined data
# ...

# Train your model on the preprocessed training data
model = RandomForestClassifier()  # Replace with your preferred model
model.fit(X_train, y_train)

# Predict 'Like' column on the preprocessed test data
test_predictions = model.predict(X_test)

# Add the predicted 'Like' column to the test set
test_data['Predicted_Like'] = test_predictions

# Now, test_data contains the original features, actual 'Like' column, and predicted 'Like' column
# You can save this data to a new CSV file or perform further analysis as needed
test_data.to_csv('combined_test_results.csv', index=False)



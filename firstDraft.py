import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

reviews = pd.read_csv("reviews.csv")
requests = pd.read_csv("requests.csv")
recipes = pd.read_csv("recipes.csv")
diet = pd.read_csv("diet.csv")

trainingReviews = reviews.iloc[42814:140196]


#----------------------------------------------------------------------------------------------------------------------------

#BINARY VARIABLES IN RECIPES

cal_threshold = 600
fat_threshold = 300
chol_threshold = 100
sod_threshold = 400
carbs_threshold = 100
fiber_threshold = 3
sugar_threshold = 50
prot_threshold = 40

recipes['isHighCalorie'] = (recipes['Calories'] > cal_threshold).astype(int)
recipes['isHighFat'] = (recipes['FatContent'] > fat_threshold).astype(int)
recipes['isHighCholesterol'] = (recipes['CholesterolContent'] > chol_threshold).astype(int)
recipes['isHighSodium'] = (recipes['SodiumContent'] > sod_threshold).astype(int)
recipes['isHighCarbs'] = (recipes['CarbohydrateContent'] > carbs_threshold).astype(int)
recipes['isHighFiber'] = (recipes['FiberContent'] > fiber_threshold).astype(int)
recipes['isHighSugar'] = (recipes['SugarContent'] > sugar_threshold).astype(int)
recipes['isHighProtein'] = (recipes['ProteinContent'] > prot_threshold).astype(int)


#----------------------------------------------------------------------------------------------------------------------------

#CREATING THE REQUESTRELEVANCE SCORE

#HighProtein,LowFat,LowSugar,HighFiber

# Descriptive Statistics
# print(requests['HighCalories'].value_counts())

# Visualization
# sns.countplot(x='HighCalories', data=requests)
# plt.title('Distribution of Responses for HighCalories')
# plt.show()

#-----------------------------------------------------------------------------------------------------------------------------

# MERGING DATASETS

#reviewsAndRequests = pd.merge(trainingReviews, requests)
#reviewsAndRequestsAndRecipes = pd.merge(reviewsAndRequests, recipes, on='RecipeId', how='outer')
#allDatasets = pd.merge(reviewsAndRequestsAndRecipes, diet, on='AuthorId', how='outer')


#print(reviewsAndRequests["Like"])
#print(reviewsAndRequestsAndRecipes["Like"])
#print(allDatasets["Like"])

#----------------------------------------------------------------------------------------------------------------------------
#IN REVIEWS, CONVERT TRUE TO 1 AND FALSE TO 0.
trainingReviews["Like"] = trainingReviews["Like"].replace({True: 1, False: 0})
newTrainingReviews = trainingReviews
#-----------------------------------------------------------------------------------------------------------------------------
#CREATE A TOTAL TIME COLUMN IN RECIPES
recipes['TotalTime'] = recipes['CookTime'] + recipes['PrepTime']
desired_column_order = ['RecipeId', 'Name', 'TotalTime', 'RecipeCategory',
       'RecipeIngredientQuantities', 'RecipeIngredientParts', 'Calories',
       'FatContent', 'SaturatedFatContent', 'CholesterolContent',
       'SodiumContent', 'CarbohydrateContent', 'FiberContent', 'SugarContent',
       'ProteinContent', 'RecipeServings', 'RecipeYield', 'isHighCalorie',
       'isHighFat', 'isHighCholesterol', 'isHighSodium', 'isHighCarbs',
       'isHighFiber', 'isHighSugar', 'isHighProtein']
recipes = recipes[desired_column_order]
#-----------------------------------------------------------------------------------------------------------------------------
#DELETE NAME COLUMN IN RECIPES
recipes = recipes.drop(['Name'], axis=1)
#-----------------------------------------------------------------------------------------------------------------------------
#STANDARIZE REQUESTS

requests['Time'] = requests['Time'].apply(lambda s: round(s, 0))
requests['Time'] = requests['Time'].astype(int)

requests['HighProtein'] = requests['HighProtein'].apply(lambda p: 0.5 if p == 'Indifferent' else 1.0)
requests['LowSugar'] = requests['LowSugar'].apply(lambda s: 0.5 if s == 'Indifferent' else 0.0)

requests['LowFat'] = requests['LowFat'].astype(float)
requests['HighFiber'] = requests['HighFiber'].astype(float)

#-----------------------------------------------------------------------------------------------------------------------------
# delete RecipeYield column
recipes = recipes.drop(['RecipeYield'], axis=1)

# delete NA value in diet
diet.dropna(inplace=True) #do we want inplace?

#take average/median of RecipeServing

recipeServingsAvg = int(recipes['RecipeServings'].mean()) #it was 8.82 but when we convert it to int then it is 8
recipes['RecipeServings'].fillna(recipeServingsAvg, inplace=True)

unique_values = recipes['RecipeServings'].unique()
print(unique_values)  #take a look at THE number

#in Reviews delete Ratings Column
newTrainingReviews = newTrainingReviews.drop(['Rating'], axis=1)



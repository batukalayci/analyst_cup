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

#creating the Request Relevance Score

#HighProtein,LowFat,LowSugar,HighFiber

# Descriptive Statistics
# print(requests['HighCalories'].value_counts())

# Visualization
# sns.countplot(x='HighCalories', data=requests)
# plt.title('Distribution of Responses for HighCalories')
# plt.show()

#-----------------------------------------------------------------------------------------------------------------------------

# merging datasets

#reviewsAndRequests = pd.merge(trainingReviews, requests)
#reviewsAndRequestsAndRecipes = pd.merge(reviewsAndRequests, recipes, on='RecipeId', how='outer')
#allDatasets = pd.merge(reviewsAndRequestsAndRecipes, diet, on='AuthorId', how='outer')


#print(reviewsAndRequests["Like"])
#print(reviewsAndRequestsAndRecipes["Like"])
#print(allDatasets["Like"])
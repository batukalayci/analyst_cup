import pandas as pd

reviews = pd.read_csv("reviews.csv")
requests = pd.read_csv("requests.csv")
recipes = pd.read_csv("recipes.csv")
diet = pd.read_csv("diet.csv")

trainingReviews = reviews.iloc[42814:140196]

reviewsAndRequests = pd.merge(trainingReviews, requests)

reviewsAndRequestsAndRecipes = pd.merge(reviewsAndRequests, recipes, on='RecipeId', how='outer')

allDatasets = pd.merge(reviewsAndRequestsAndRecipes, diet, on='AuthorId', how='outer')

print(allDatasets)

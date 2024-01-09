# analyst_cup
Repo for AC

Data Preprocessing (w/ descending Priority): 
- in reviews, convert TRUE to 1 and FALSE to 0
- create a total time column in recipes
- create column for high calories, highProtein etc. bool in recipes
- delete Name column in recipes
- check columns with NA values - decide what to do with them in recipes
- for NA values:
    - in Diets, only one NA Value - delete
    - in Recipe
        - delete RecipeYield column
        - 
- create RequestRelevanceScore Column after merging
- check how important variables are (with p-value or R-squared) in all
- threshold for correlation (?)


check if necessary:
- standardize recipe yield in recipes
- create column for vegan/vegetarian/meat in recipes



# analyst_cup
Repo for AC

Data Preprocessing (w/ descending Priority): 
- in reviews, convert TRUE to 1 and FALSE to 0 - BATU
- create a total time column in recipes - BATU
- create column for high calories, highProtein etc. bool in recipes
- delete Name column in recipes - BATU
- for NA values: - NESLIHAN
    - in Diets, only one NA Value - delete
    - in Recipe
        - delete RecipeYield column
        - take average/median of RecipeServing
    - in Reviews
        - delete Ratings Column
    - in Requests
        - no NA values
- in Requests, in column Time, round to nearest integer (keep in seconds) - DURU
- in Requests, in columns HighCalories, etc.: change integer to double - DURU
- in Requests, in columns HighCalories, etc.: change Yes -> 1, No -> 0, Indifferent -> 0.5 - DURU
- merge datasets
- create RequestRelevanceScore Column after merging
- check how important variables are (with p-value or R-squared) in all - ON SATURDAY


Check if necessary:
- threshold for correlation (?)
- create column for vegan/vegetarian/meat in recipes
- keep RecipeIngredientQuantities and RecipeCategory Column in back of head


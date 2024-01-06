import pandas as pd

reviews = pd.read_csv("reviews.csv")
trainingReviews = reviews.iloc[42814:140196]
print(trainingReviews)




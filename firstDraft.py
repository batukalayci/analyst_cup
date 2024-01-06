import pandas as pd

reviews = pd.read_csv("reviews.csv")
trainingReviews = reviews.iloc[42814:140196]
trainingReviews.to_csv("path_to_your_new_dataset.csv", index=False)
print(trainingReviews)

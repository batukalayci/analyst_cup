import pandas as pd

reviews = pd.read_csv("reviews.csv")
trainingReviews = reviews.iloc[42814:140196]

requests = pd.read_csv("requests.csv")

reviewsAndRequests = pd.merge(trainingReviews, requests)
print(reviewsAndRequests)

trainingReviews.to_csv("path_to_your_new_dataset.csv", index=False)



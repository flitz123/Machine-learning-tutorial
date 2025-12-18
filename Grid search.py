'''
Grid Search: trying out different values and then pick the value that gives the best score. 
If we had to select the values for two or more parameters, we would evaluate all combinations of the sets of values thus forming a grid of values.
'''

from sklearn import datasets
from sklearn.linear_model import LogisticRegression

# Using Default Parameters: generate without a grid search using only the base parameters.
# To get started we must first load in the dataset we will be working with.

iris = datasets.load_iris()

X = iris['data']
y = iris['target']

logit = LogisticRegression(max_iter=10000)

print(logit.fit(X, y))

print(logit.score(X, y))

# Implementing Grid Search
'''
We will follow the same steps of before except this time we will set a range of values for C.
Knowing which values to set for the searched parameters will take a combination of domain knowledge and practice.
Since the default value for C is 1, we will set a range of values surrounding it.

Higher values of C tell the model, the training data resembles real world information, place a greater weight on the training data. 
While lower values of C do the opposite.
'''
C = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2]

# First we will create an empty list to store the score within.
scores = []

# To change the values of C we must loop over the range of values and update the parameter each time.
for choice in C:
    logit.set_params(C=choice)
    logit.fit(X, y)
    scores.append(logit.score(X, y))

# With the scores stored in a list, we can evaluate what the best choice of C is.
print(f'Scores:{scores}')

# Results Explained
'''
We can see that the lower values of C performed worse than the base parameter of 1. 
However, as we increased the value of C to 1.75 the model experienced increased accuracy.
It seems that increasing C beyond this amount does not help increase model accuracy.
'''

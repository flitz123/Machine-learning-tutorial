'''
Logistic regression aims to solve classification problems. 
It does this by predicting categorical outcomes, unlike linear regression that predicts a continuous outcome.

In the simplest case there are two outcomes, which is called binomial, an example of which is predicting if a tumor is malignant or benign.
Here we will be using basic logistic regression to predict a binomial variable. This means it has only two possible outcomes.
'''

import numpy
from sklearn import linear_model

# X represents the size of a tumor in centimeters.
X = numpy.array([3.78, 2.44, 2.09, 0.14, 1.72, 1.65, 4.92,
                4.37, 4.96, 4.52, 3.69, 5.88]).reshape(-1, 1)
# Note: X has to be reshaped into a column from a row for the LogisticRegression() function to work.

# y represents whether or not the tumor is cancerous (0 for "No", 1 for "Yes").
y = numpy.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])

logr = linear_model.LogisticRegression()
logr.fit(X, y)

predicted = logr.predict(numpy.array([3.46]).reshape(-1, 1))

print(f'Predicted:{predicted}')

# Co-efficient
'''
In logistic regression the coefficient is the expected change in log-odds of having the outcome per unit change in X.
This does not have the most intuitive understanding so let's use it to create something that makes more sense, odds.
'''
log_odds = logr.coef_
odds = numpy.exp(log_odds)

print(f'Odds:{odds}')

# Probability
'''
The coefficient and intercept values can be used to find the probability that each tumor is cancerous.
Create a function that uses the model's coefficient and intercept values to return a new value. 
This new value represents probability that the given observation is a tumor:
'''


def logit2prob(logr, X):
    # To find the log-odds for each observation, we must first create a formula that looks similar to the one from linear regression, extracting the coefficient and the intercept.
    log_odds = logr.coef_ * X + logr.intercept_
    # To then convert the log-odds to odds we must exponentiate the log-odds.
    odds = numpy.exp(log_odds)
    # Now that we have the odds, we can convert it to probability by dividing it by 1 plus the odds.
    probability = odds / (1 + odds)
    return (probability)


print(f'probability:{logit2prob(logr, X)}')
# Results Explained
'''
3.78 0.61 The probability that a tumor with the size 3.78cm is cancerous is 61%.
2.44 0.19 The probability that a tumor with the size 2.44cm is cancerous is 19%.
2.09 0.13 The probability that a tumor with the size 2.09cm is cancerous is 13%.
'''

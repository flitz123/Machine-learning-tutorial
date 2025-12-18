import pandas as pd
from sklearn import linear_model

df = pd.read_csv('Multiple regression data.csv')

X = df[['Weight', 'Volume']]
y = df['CO2']

regr = linear_model.LinearRegression()
regr.fit(X, y)

print(regr.coef_)  # output[0.00755095 0.00780526]

# predict the CO2 emission of a car where the weight is 3300g, and the volume is 1300ccm:
predictedCO2 = regr.predict(pd.DataFrame([[3300, 1300]]))
print(predictedCO2)  # output[114.75968007]

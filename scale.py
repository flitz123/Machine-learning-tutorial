import pandas
from sklearn import linear_model
# StandardScaler() returns a Scaler object with methods for transforming data sets.
from sklearn.preprocessing import StandardScaler
scale = StandardScaler()
# Scale is used when your data has different values, and even different measurement units, it can be difficult to compare them.

df = pandas.read_csv("car_data.csv")

X = df[['Weight', 'Volume']]
y = df['CO2']

scaledX = scale.fit_transform(X)

print(scaledX)

regr = linear_model.LinearRegression()
regr.fit(scaledX, y)

scaled = scale.transform([[2300, 1.3]])

predictedCO2 = regr.predict(scaled)
print(f'Result is: {predictedCO2}')

'''
There are different methods for scaling data, in this tutorial we will use a method called standardization.
The standardization method uses this formula:

z = (x - u) / s

Where z is the new value, x is the original value, u is the mean and s is the standard deviation.

If you take the weight column from the data set above, the first value is 790, and the scaled value will be:

(790 - 1292.23) / 238.74 = -2.1
If you take the volume column from the data set above, the first value is 1.0, and the scaled value will be:

(1.0 - 1.61) / 0.38 = -1.59
'''

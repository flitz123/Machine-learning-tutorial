'''
regression is used when you try to find the relationship between variables.
In Machine Learning, and in statistical modeling, that relationship is used to predict the outcome of future events.
'''

from scipy.stats import linregress
import matplotlib.pyplot as plt
import sys
import matplotlib
matplotlib.use('Agg')


x = [5, 7, 8, 7, 2, 17, 2, 9, 4, 11, 12, 9, 6]
y = [99, 86, 87, 88, 111, 86, 103, 87, 94, 78, 77, 85, 86]

'''
Execute a method that returns some important key values of Linear Regression:

Relationship - the coefficient of correlation - is called r.
The r value ranges from -1 to 1, where 0 means no relationship, and 1 (and -1) means 100% related.
'''
slope, interscept, r, p, std_err = linregress(x, y)
print(r)

'''
Create a function that uses the slope and intercept values to return a new value. 
This new value represents where on the y-axis the corresponding x value will be placed:

To predict future values, we need the same myfunc() function 
'''
def myfunc(x): return slope * x + interscept


speed = myfunc(10)
print(speed)

'''
Run each value of the x array through the function. 
This will result in a new array with new values for the y-axis:
'''
mymodel = list(map(myfunc, x))

plt.scatter(x, y)
plt.plot(x, mymodel)
plt.show()

plt.savefig(sys.stdout.buffer)
sys.stdout.flush()

'''
In the example below, the x-axis represents age, and the y-axis represents speed. 
We have registered the age and speed of 13 cars as they were passing a tollbooth. 
Let us see if the data we collected could be used in a linear regression:
'''

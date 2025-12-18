import matplotlib.pyplot as plt
import sys
import matplotlib
matplotlib.use('Agg')


x = [5, 7, 8, 7, 2, 17, 2, 9, 4, 11, 12, 9, 6]
y = [99, 86, 87, 88, 111, 86, 103, 87, 94, 78, 77, 85, 86]


# Use the scatter() method to draw a scatter plot diagram
# A scatter plot is a diagram where each value in the data set is represented by a dot.
plt.scatter(x, y)
plt.show()

plt.savefig(sys.stdout.buffer)
sys.stdout.flush

# Three lines to make our compiler able to draw:
import matplotlib.pyplot as plt
import numpy
import sys
import matplotlib
matplotlib.use('Agg')

# array with 100000 random numbers for data distribution
x1 = numpy.random.uniform(0.0, 5.0, 1000)
print(x1)

# values are concentrated around a given value( normal data distribution/Gaussian data distribution)
x2 = numpy.random.normal(5.0, 1.0, 1000)
print(x2)

plt.hist(x1, 100)
plt.show()

# Two  lines to make our compiler able to draw:
plt.savefig(sys.stdout.buffer)
sys.stdout.flush()

from sklearn import metrics
import matplotlib.pyplot as plt
import sys
import numpy
import matplotlib
matplotlib.use('Agg')

actual = numpy.random.binomial(1, .9, size=1000)
predicted = numpy.random.binomial(1, .9, size=1000)

Accuracy = metrics.accuracy_score(actual, predicted)
Precision = metrics.precision_score(actual, predicted)
F1_score = metrics.f1_score(actual, predicted)
Sensitivity_recall = metrics.recall_score(actual, predicted)
Specificity = metrics.recall_score(actual, predicted, pos_label=0)

print(f"{'Accuracy':Accuracy, 'Precision':Precision, 'F1_score':F1_score, 'Sensitivity_recall':Sensitivity_recall, 'Specificity_recall':Specificity_recall}")
# Output: {'Accuracy': 0.809, 'Precision': 0.8890134529147982, 'Sensitivity_recall': 0.896045197740113, 'Specificity': 0.1391304347826087, 'F1_score': 0.8925154755205402}

# Once metrics is imported we can use the confusion matrix function on our actual and predicted values.
confusion_matrix = metrics.confusion_matrix(actual, predicted)

# To create a more interpretable visual display we need to convert the table into a confusion matrix display.
cm_dispay = metrics.ConfusionMatrixDisplay(
    confusion_matrix=confusion_matrix, display_labels=[0, 1])

cm_dispay.plot()
plt.show()

plt.savefig(sys.stdout.buffer)
sys.stdout.flush

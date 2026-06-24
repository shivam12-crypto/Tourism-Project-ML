import matplotlib.pyplot as plt
import seaborn as sns
import sys

# create path
sys.path.append(r"E:\machine_learning_environment\Tourism Project")
from machine_learning.supervised_learning.model.KNN_clf import x_train,x_test,y_train,y_test
from machine_learning.supervised_learning.model_hypertuning.KNN_clf_hypertuning import best_model
from sklearn.metrics import accuracy_score

# change in neighbors vs model performance
neighbors = [5,10,15,20,25]
acc = []

for n in neighbors:
    best_model.set_params(knn__n_neighbors=n)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    acc.append(accuracy_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
plt.plot(neighbors,acc,color="turquoise",marker=">")
plt.xlabel("Number of Neighbors")
plt.ylabel("Accuracy")
plt.title("Change in Neighbors vs Model Performance")
plt.show()
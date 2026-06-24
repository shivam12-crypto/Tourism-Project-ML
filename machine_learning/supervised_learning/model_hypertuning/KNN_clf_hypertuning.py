from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score,classification_report

import pandas as pd
import sys

# create path
sys.path.append(r"E:\machine_learning_environment\Tourism Project")
from machine_learning.supervised_learning.model.KNN_clf import x_train,x_test,y_train,y_test,base_model

# model hypertuning
param_knn = {
    "knn__n_neighbors" : [5,10,15,20,25],
    "knn__metric" : ["euclidean","manhattan","minkowski"],
    "knn__weights" : [None,"uniform","distance"],
    "knn__p" : [1,2]
}

grid_knn = GridSearchCV(estimator=base_model,param_grid=param_knn,cv=3,scoring="accuracy",n_jobs=-1)
grid_knn.fit(x_train,y_train)

print("Best Parameter :", grid_knn.best_params_)
print("Best Score :", grid_knn.best_score_)

# model evaluation(best model)
best_model = grid_knn.best_estimator_
pred = best_model.predict(x_test)

print("Accuracy Score :", accuracy_score(y_test,pred))
print("\nClassification Report :\n",classification_report(y_test,pred))
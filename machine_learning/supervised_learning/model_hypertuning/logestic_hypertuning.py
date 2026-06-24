from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score,classification_report

import pandas as pd
import sys

# create path
sys.path.append(r"E:\machine_learning_environment\Tourism Project")
from machine_learning.supervised_learning.model.log_model import x_train,x_test,y_train,y_test,base_model

# model hypertuning
param_log = {
    "log_model__C" : [0,0.3,0.5,0.7,1],
    "log_model__solver" : ["lbfgs","liblinear","newton-cholesky","saga"],
    "log_model__penalty" : ["l1","l2","elasticnet"],
    "log_model__max_iter" : [500,1500,3000,5000],
    "log_model__class_weight" : [None,"uniform","balanced"]
}

grid_log = GridSearchCV(estimator=base_model,param_grid=param_log,cv=3,scoring="accuracy",n_jobs=-1)
grid_log.fit(x_train,y_train)

print("Best Parameter :", grid_log.best_params_)
print("Best Score :", grid_log.best_score_)

# model evaluation(best model)
best_model = grid_log.best_estimator_
pred = grid_log.predict(x_test)

print("Accuracy Score :", accuracy_score(y_test,pred))
print("\nClassification Report :\n",classification_report(y_test,pred))
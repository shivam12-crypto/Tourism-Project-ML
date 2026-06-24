from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score,classification_report

import sys
import warnings

warnings.filterwarnings("ignore")

# create path
sys.path.append(r"E:\machine_learning_environment\Tourism Project")
from machine_learning.supervised_learning.model.SVC import x_train,x_test,y_train,y_test,base_model

# model hypertuning
param_svc = {
    "svc__C" : [0,0.3,0.5,0.7,1],
    "svc__kernel" : ["linear","poly","rbf","sigmoid"],
    "svc__max_iter" : [500,1500,4000,7500],
    "svc__gamma" : ["auto","scale"],
    "svc__decision_function_shape" : ["ovo","ovr"],
    "svc__class_weight" : [None,"uniform","balanced"]
}

grid_svc = GridSearchCV(estimator=base_model,param_grid=param_svc,cv=3,scoring="accuracy",n_jobs=-1)
grid_svc.fit(x_train,y_train)

print("Best Parameter :", grid_svc.best_params_)
print("Best Score :", grid_svc.best_score_)

# model evaluation(best model)
best_model = grid_svc.best_estimator_
pred = best_model.predict(x_test)

print("Accuracy Score :", accuracy_score(y_test,pred))
print("\nClassification Report :\n",classification_report(y_test,pred))
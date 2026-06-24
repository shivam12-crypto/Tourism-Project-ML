from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score,classification_report

import sys

# create path
sys.path.append(r"E:\machine_learning_environment\Tourism Project")
from machine_learning.supervised_learning.model.decision_tree_clf import x_train,x_test,y_train,y_test,base_model

# model hypertuning
param_dt = {
    "dt__ccp_alpha" : [0,0.3,0.5,0.7,1],
    "dt__criterion" : ["gini","entropy"],
    "dt__max_depth" : [3,5,7,9],
    "dt__min_samples_leaf" : [2,4,6,8],
    "dt__max_features" : [None,"sqrt","log2"],
    "dt__max_leaf_nodes" : [10,20,30,40],
    "dt__class_weight" : [None,"uniform","balanced"]
}

grid_dt = GridSearchCV(estimator=base_model,param_grid=param_dt,cv=3,scoring="accuracy",n_jobs=-1)
grid_dt.fit(x_train,y_train)

print("Best Parameter :", grid_dt.best_params_)
print("Best Score :", grid_dt.best_score_)

# model evaluation(best model)
best_model = grid_dt.best_estimator_
pred = best_model.predict(x_test)

print("Accuracy Score :", accuracy_score(y_test,pred))
print("\nClassification Report :\n",classification_report(y_test,pred))
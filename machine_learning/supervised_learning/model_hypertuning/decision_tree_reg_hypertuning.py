from sklearn.model_selection import GridSearchCV
from sklearn.metrics import root_mean_squared_error,r2_score

import sys

# create path
sys.path.append(r"E:\machine_learning_environment\Tourism Project")
from machine_learning.supervised_learning.model.decision_tree_reg import x_train,x_test,y_train,y_test,base_model


# model hypertuning
param_dt = {
    "dt__ccp_alpha" : [0,0.3,0.5,0.7,1],
    "dt__criterion" : ["squared_error","absolute_error","friedman_mse"],
    "dt__splitter" : ["best","random"],
    "dt__max_depth" : [3,5,7,9],
    "dt__min_samples_split" : [2,4,6,8],
    "dt__min_samples_leaf" : [1,3,5,7],
    "dt__max_leaf_nodes" : [10,20,30,40],
    "dt__max_features" : [None,"sqrt","log2"]
}

grid_dt = GridSearchCV(estimator=base_model,param_grid=param_dt,scoring="neg_root_mean_squared_error",cv=3,n_jobs=-1)
grid_dt.fit(x_train,y_train)

print("Best Parameter :", grid_dt.best_params_)
print("Best Score :", grid_dt.best_score_)

# model evaluation(best model)
best_model = grid_dt.best_estimator_
pred = best_model.predict(x_test)

print("RMSE :", root_mean_squared_error(y_test,pred))
print("R2 Score :", r2_score(y_test,pred))
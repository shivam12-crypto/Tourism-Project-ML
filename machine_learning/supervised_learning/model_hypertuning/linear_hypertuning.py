from sklearn.model_selection import GridSearchCV
from sklearn.metrics import root_mean_squared_error,r2_score

import pandas as pd
import sys

# create path
sys.path.append(r"E:\machine_learning_environment\Tourism Project")
from machine_learning.supervised_learning.model.linear_model import x_train,x_test,y_train,y_test,base_model

# model hypertuning
# ridge model

param_rige = {
    "ridge__alpha" : [0,0.3,0.5,0.7,1],
    "ridge__solver" : ["auto","cholesky","lsqr","lbfgs"],
    "ridge__max_iter" : [500,1000,2500,5000]
}

grid_ridge = GridSearchCV(estimator=base_model["ridge"],param_grid=param_rige,cv=3,scoring="neg_root_mean_squared_error",n_jobs=-1)
grid_ridge.fit(x_train,y_train)

print("Bset Parameter :", grid_ridge.best_params_)
print("Best Score :", grid_ridge.best_score_)

# lasso model
param_lasso = {
    "lasso__alpha" : [0,0.3,0.5,0.7,1],
    "lasso__selection" : ["cyclic","random"],
    "lasso__max_iter" : [500,1000,2500,5000]
}

grid_lasso = GridSearchCV(estimator=base_model["lasso"],param_grid=param_lasso,cv=3,scoring="neg_root_mean_squared_error",n_jobs=-1)
grid_lasso.fit(x_train,y_train)

print("Best Parameter :", grid_lasso.best_params_)
print("Best Score :", grid_lasso.best_score_)

# elastic_net
param_elastic = {
    "elastic__alpha" : [0,0.3,0.5,0.7,1],
    "elastic__selection" : ["cyclic","random"],
    "elastic__l1_ratio" : [0,0.5,1],
    "elastic__max_iter" : [500,1000,2500,5000]
}

grid_elastic = GridSearchCV(estimator=base_model["elastic"],param_grid=param_elastic,cv=3,scoring="neg_root_mean_squared_error",n_jobs=-1)
grid_elastic.fit(x_train,y_train)

print("Best Parameter :", grid_elastic.best_params_)
print("Best Score :", grid_elastic.best_score_)

# best model
best_model = {
    "ridge" : grid_ridge.best_estimator_,
    "lasso" : grid_lasso.best_estimator_,
    "elastic" : grid_elastic.best_estimator_
}

# model evaluation(best model)
result_best = []
for name,model in best_model.items():
    pred = model.predict(x_test)
    rmse = root_mean_squared_error(y_test,pred)
    r2 = r2_score(y_test,pred)
    result_best.append((name,rmse,r2))

result_best_df = pd.DataFrame(result_best,columns=["Model","RMSE","R2 Score"])
result_best_df
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import root_mean_squared_error,r2_score

import pandas as pd
import sys

# create path
sys.path.append(r"E:\machine_learning_environment\Tourism Project")
from machine_learning.supervised_learning.model.ensemble_learning_reg import x_train,x_test,y_train,y_test,base_model

# model hypertuning
# random forest model
param_rf = {
    "rf__n_estimators" : [100,150,200],
    "rf__ccp_alpha" : [0,0.3,0.5,0.7,1],
    "rf__criterion" : ["squared_error","absolute_error","friedman_mse"],
    "rf__min_samples_split" : [2,4,6,8],
    "rf__min_samples_leaf" : [1,3,5,7],
    "rf__max_leaf_nodes" : [10,20,30],
    "rf__max_features" : [None,"sqrt","log2"]
}

grid_rf = GridSearchCV(estimator=base_model["random_forest"],param_grid=param_rf,scoring="neg_root_mean_squared_error",cv=3,n_jobs=-1)
grid_rf.fit(x_train,y_train)

print("Best Parameter :", grid_rf.best_params_)
print("Best Score :", grid_rf.best_score_)

# ada_boost
param_ada = {
    "ada__n_estimators" : [50,100,150],
    "ada__learning_rate" : [0.05,0,1,0.15,0.2],
    "ada__loss" : ["linear","square","exponential"]
}

grid_ada = GridSearchCV(estimator=base_model["ada_boost"],param_grid=param_ada,scoring="neg_root_mean_squared_error",cv=3,n_jobs=-1)
grid_ada.fit(x_train,y_train)

print("Best Parameters :", grid_ada.best_params_)
print("Best Score :", grid_ada.best_score_)

# gd_boost
param_gd = {
    "gd__n_estimators" : [100,150,200],
    "gd__ccp_alpha" : [0,0.3,0.5,0.7,1],
    "gd__learning_rate" : [0.05,0.1,0.15,0.2],
    "gd__criterion" : ["squared_error","absolute_error","friedman_mse"],
    "gd__min_samples_split" : [2,4,6,8],
    "gd__min_samples_leaf" : [1,3,5,7],
    "gd__max_leaf_nodes" : [10,20,30],
    "gd__max_features" : [None,"sqrt","log2"]
}

grid_gd = GridSearchCV(estimator=base_model["gd_boost"],param_grid=param_gd,scoring="neg_root_mean_squared_error",cv=3,n_jobs=-1)
grid_gd.fit(x_train,y_train)

print("Best Parameters :", grid_gd.best_params_)
print("Best Score :", grid_gd.best_score_)

# model evaluation(best model)
best_model = {
    "random_forest" : base_model["random_forest"],
    "ada_boost" : grid_ada.best_estimator_,
    "gd_boost" : grid_gd.best_estimator_
}

results_best = []
for name,model in best_model.items():
    pred = model.predict(x_test)
    rmse = root_mean_squared_error(y_test,pred)
    r2 = r2_score(y_test,pred)
    results_best.append((name,rmse,r2))

results_best_df = pd.DataFrame(results_best,columns=["Model","RMSE","R2 Score"])
results_best_df
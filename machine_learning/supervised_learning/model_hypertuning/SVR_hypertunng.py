from sklearn.model_selection import GridSearchCV
from sklearn.metrics import root_mean_squared_error,r2_score

import pandas as pd
import sys

# create path
sys.path.append(r"E:\machine_learning_environment\Tourism Project")
from machine_learning.supervised_learning.model.SVR import x_train,x_test,y_train,y_test,base_model

# model hypertuning
param_svr = {
    "svr__C" : [0,0.3,0.5,0.7,1],
    "svr__kernel" : ["linear","poly","rbf","sigmoid"],
    "svr__epsilon" : [0.1,0.3,0.5,0.7],
    "svr__max_iter" : [500,1500,4000,7500],
    "svr__gamma" : ["auto","scale"]
}

grid_svr = GridSearchCV(estimator=base_model,param_grid=param_svr,cv=3,scoring="neg_root_mean_squared_error",n_jobs=-1)
grid_svr.fit(x_train,y_train)

print("Best Parameter :", grid_svr.best_params_)
print("Best Score :", grid_svr.best_score_)

# model evaluation(best model)
best_model = grid_svr.best_estimator_
pred = best_model.predict(x_test)

print("RMSE :", root_mean_squared_error(y_test,pred))
print("R2 Score :", r2_score(y_test,pred))
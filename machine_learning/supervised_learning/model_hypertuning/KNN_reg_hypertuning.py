from sklearn.model_selection import GridSearchCV
from sklearn.metrics import root_mean_squared_error,r2_score

import sys

# create path
sys.path.append(r"C:\Users\Admin\Desktop\Tourism Project\machine learning\supervised_learning")
from machine_learning.supervised_learning.model.KNN_reg import x_train,x_test,y_train,y_test,base_model

# model hypertuning
param_knn = {
    "knn__n_neighbors" : [5,10,15,20,25],
    "knn__metric" : ["euclidean","manhattan","minkowski"],
    "knn__weights" : [None,"uniform","distance"],
    "knn__p" : [1,2]
}

grid_knn = GridSearchCV(estimator=base_model,param_grid=param_knn,scoring="neg_root_mean_squared_error",cv=3,n_jobs=-1)
grid_knn.fit(x_train,y_train)

print("Best Parameter :", grid_knn.best_params_)
print("Best Score :", grid_knn.best_score_)

# model evaluation(best model)
best_model = grid_knn.best_estimator_
pred = best_model.predict(x_test)

print("RMSE :", root_mean_squared_error(y_test,pred))
print("R2 Score :", r2_score(y_test,pred))
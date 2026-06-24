import matplotlib.pyplot as plt
import seaborn as sns
import sys

# create path
sys.path.append(r"E:\machine_learning_environment\Tourism Project")
from machine_learning.supervised_learning.model.linear_model import x_train,x_test,y_train,y_test
from machine_learning.supervised_learning.model_hypertuning.linear_hypertuning import best_model,result_best_df
from sklearn.metrics import r2_score,root_mean_squared_error

# model performance
fig,axes = plt.subplots(1,2,figsize=(12,5))
axes[0].bar(result_best_df["Model"],result_best_df["RMSE"],color="darkslategray")
axes[0].set_xlabel("Model")
axes[0].set_ylabel("Score")
axes[0].set_title("RMSE Score")

axes[1].bar(result_best_df["Model"],result_best_df["R2 Score"],color="lime")
axes[1].set_xlabel("Model")
axes[1].set_ylabel("Score")
axes[1].set_title("R2 Score")

plt.suptitle("Model Performance")
plt.tight_layout()
plt.show()

# change in alpha vs model performance
alpha = [0,0.3,0.5,0.7,1]
r2_ridge = []
r2_lasso = []
r2_elastic = []

for a in alpha:
    best_model["ridge"].set_params(ridge__alpha=a)
    best_model["lasso"].set_params(lasso__alpha=a)
    best_model["elastic"].set_params(elastic__alpha=a)
    best_model["ridge"].fit(x_train,y_train)
    best_model["lasso"].fit(x_train,y_train)
    best_model["elastic"].fit(x_train,y_train)
    pred_ridge = best_model["ridge"].predict(x_test)
    pred_lasso = best_model["lasso"].predict(x_test)
    pred_elastic = best_model["elastic"].predict(x_test)
    r2_ridge.append(r2_score(y_test,pred_ridge))
    r2_lasso.append(r2_score(y_test,pred_lasso))
    r2_elastic.append(r2_score(y_test,pred_elastic))

# plot
fig,axes = plt.subplots(1,3,figsize=(12,5))
axes[0].plot(alpha,r2_ridge,marker="d",color="olivedrab")
axes[0].set_xlabel("Alpha")
axes[0].set_ylabel("Score")
axes[0].set_title("Ridge Model")

axes[1].plot(alpha,r2_lasso,marker="p",linestyle="--",color="cadetblue")
axes[1].set_xlabel("Alpha")
axes[1].set_ylabel("Score")
axes[1].set_title("Lasso Model")

axes[2].plot(alpha,r2_elastic,marker="^",linestyle="-.",color="blueviolet")
axes[2].set_xlabel("Alpha")
axes[2].set_ylabel("Score")
axes[2].set_title("ElasticNet Model")

plt.suptitle("Change in Alpha vs Model Performance")
plt.tight_layout()
plt.show()

# change in solver vs model performance
solver = ["auto","cholesky","lsqr","sparse_cg"]
rmse = []
r2 = []

for s in solver:
    best_model["ridge"].set_params(ridge__solver=s)
    best_model["ridge"].fit(x_train,y_train)
    pred = best_model["ridge"].predict(x_test)
    rmse.append(root_mean_squared_error(y_test,pred))
    r2.append(r2_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
sns.barplot(x=solver,y=rmse,palette="husl")
plt.xlabel("Solver")
plt.ylabel("Score")
plt.title("RMSE Score")

plt.subplot(1,2,2)
sns.barplot(x=solver,y=r2,palette="YlOrBr")
plt.xlabel("Solver")
plt.ylabel("Score")
plt.title("R2 Score")

plt.suptitle("Change in Solver vs Model Performance(Ridge Model)")
plt.tight_layout()
plt.show()

# change in max iteration vs model performance
max_iter = [500,1500,2500,3500,7000,10000]
r2_ridge = []
r2_lasso = []
r2_elastic = []

for m in max_iter:
    best_model["ridge"].set_params(ridge__max_iter=m)
    best_model["lasso"].set_params(lasso__max_iter=m)
    best_model["elastic"].set_params(elastic__max_iter=m)
    best_model["ridge"].fit(x_train,y_train)
    best_model["lasso"].fit(x_train,y_train)
    best_model["elastic"].fit(x_train,y_train)
    pred_ridge = best_model["ridge"].predict(x_test)
    pred_lasso = best_model["lasso"].predict(x_test)
    pred_lasso = best_model["elastic"].predict(x_test)
    r2_ridge.append(r2_score(y_test,pred_ridge))
    r2_lasso.append(r2_score(y_test,pred_ridge))
    r2_elastic.append(r2_score(y_test,pred_ridge))

# plot
fig,axes = plt.subplots(1,3,figsize=(12,5))
axes[0].plot(max_iter,r2_ridge,linestyle="dashdot",marker="*",color="darkolivegreen")
axes[0].set_xlabel("Max Iterations")
axes[0].set_ylabel("Score")
axes[0].set_title("Ridge Model")

axes[1].plot(max_iter,r2_lasso,linestyle=":",marker="o",color="palegreen")
axes[1].set_xlabel("Max Iterations")
axes[1].set_ylabel("Score")
axes[1].set_title("Lasso Model")

axes[2].plot(max_iter,r2_elastic,marker="P",color="aqua")
axes[2].set_xlabel("Max Iterations")
axes[2].set_ylabel("Score")
axes[2].set_title("ElasticNet Model")

plt.suptitle("Change in Max Iterations vs Model Performnace")
plt.tight_layout()
plt.show()

# change in l1_ratio vs model performance
ratio = [0,0.5,1]
rmse = []
r2 = []

for r in ratio:
    best_model["elastic"].set_params(elastic__l1_ratio=r)
    best_model["elastic"].fit(x_train,y_train)
    pred = best_model["elastic"].predict(x_test)
    rmse.append(root_mean_squared_error(y_test,pred))
    r2.append(r2_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
sns.barplot(x=ratio,y=rmse,palette="ocean")
plt.xlabel("L1 Ratio")
plt.ylabel("Score")
plt.title("RMSE Score")

plt.subplot(1,2,2)
sns.barplot(x=ratio,y=r2,palette="bright")
plt.xlabel("L1 Ratio")
plt.ylabel("Score")
plt.title("R2 Score")

plt.suptitle("Change in L1 Ratio vs Model Performance")
plt.tight_layout()
plt.show()

# change in selection vs model performance
select = ["cyclic","random"]
r2_lasso = []
r2_elastic = []

for s in select:
    best_model["lasso"].set_params(lasso__selection=s)
    best_model["elastic"].set_params(elastic__selection=s)
    best_model["lasso"].fit(x_train,y_train)
    best_model["elastic"].fit(x_train,y_train)
    pred_lasso = best_model["lasso"].predict(x_test)
    pred_elastic = best_model["elastic"].predict(x_test)
    r2_lasso.append(r2_score(y_test,pred_lasso))
    r2_elastic.append(r2_score(y_test,pred_elastic))

# plot
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
sns.barplot(x=select,y=r2_lasso,palette="tab10")
plt.xlabel("Selection")
plt.ylabel("Score")
plt.title("Lasso Model")

plt.subplot(1,2,2)
sns.barplot(x=select,y=r2_elastic,palette="mako")
plt.xlabel("Selection")
plt.ylabel("Score")
plt.title("ElasticNet Model")

plt.suptitle("Change in Selection vs Model Performance")
plt.tight_layout()
plt.show()
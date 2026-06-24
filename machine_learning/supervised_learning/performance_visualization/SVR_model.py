import matplotlib.pyplot as plt
import seaborn as sns
import sys

# create path
sys.path.append(r"E:\machine_learning_environment\Tourism Project")
from machine_learning.supervised_learning.model.SVR import x_train,x_test,y_train,y_test
from machine_learning.supervised_learning.model_hypertuning.SVR_hypertunng import best_model
from sklearn.metrics import root_mean_squared_error,r2_score

# change in c vs model performance
c = [0.1,0.3,0.5,0.7,1]
rmse = []
r2 = []

for i in c:
    best_model.set_params(svr__C=i)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    rmse.append(root_mean_squared_error(y_test,pred))
    r2.append(r2_score(y_test,pred))

# plot
fig,axes = plt.subplots(1,2,figsize=(12,5))
axes[0].plot(c,rmse,color="goldenrod",marker="^")
axes[0].set_xlabel("C")
axes[0].set_ylabel("Score")
axes[0].set_title("Root Mean Squared Error")

axes[1].plot(c,r2,linestyle="--",color="turquoise",marker="d")
axes[1].set_xlabel("C")
axes[1].set_ylabel("Score")
axes[1].set_title("R2 Score")

plt.suptitle("Change in C vs Model Performance")
plt.tight_layout()
plt.show()

# change in kernel vs model prediction
kernel = ["linear","poly","rbf","sigmoid"]
rmse = []
r2 = []

for k in kernel:
    best_model.set_params(svr__kernel=k)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    rmse.append(root_mean_squared_error(y_test,pred))
    r2.append(r2_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
sns.barplot(x=kernel,y=rmse,palette="crest")
plt.xlabel("Kernel")
plt.ylabel("Score")
plt.title("Root Mean Squared Error")

plt.subplot(1,2,2)
sns.barplot(x=kernel,y=r2,palette="mako")
plt.xlabel("Kernel")
plt.ylabel("Score")
plt.title("R2 Score")

plt.suptitle("Change in Kernel vs Model Performance")
plt.tight_layout()
plt.show()

# change in epsilon vs model performance
eps = [0.1,0.3,0.5,0.7]
rmse = []
r2 = []

for e in eps:
    best_model.set_params(svr__epsilon=e)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    rmse.append(root_mean_squared_error(y_test,pred))
    r2.append(r2_score(y_test,pred))

# plot
fig,axes = plt.subplots(1,2,figsize=(12,5))
axes[0].plot(eps,rmse,color="paleturquoise",marker="o",linestyle="dashdot")
axes[0].set_xlabel("C")
axes[0].set_ylabel("Score")
axes[0].set_title("Root Mean Squared Error")

axes[1].plot(eps,r2,color="darkseagreen",marker="P",linestyle=":")
axes[1].set_xlabel("C")
axes[1].set_ylabel("Score")
axes[1].set_title("R2 Score")

plt.suptitle("Change in C vs Model Performance")
plt.tight_layout()
plt.show()

# change in max iterations vs model performance
max_iter = [500,1500,4000,7500,10000]
rmse = []
r2 = []

for m in max_iter:
    best_model.set_params(svr__max_iter=m)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    rmse.append(root_mean_squared_error(y_test,pred))
    r2.append(r2_score(y_test,pred))

# plot
fig,axes = plt.subplots(1,2,figsize=(12,5))
axes[0].plot(max_iter,rmse,color="steelblue",marker="*")
axes[0].set_xlabel("C")
axes[0].set_ylabel("Score")
axes[0].set_title("Root Mean Squared Error")

axes[1].plot(max_iter,r2,color="teal",marker="p",linestyle="--")
axes[1].set_xlabel("C")
axes[1].set_ylabel("Score")
axes[1].set_title("R2 Score")

plt.suptitle("Change in C vs Model Performance")
plt.tight_layout()
plt.show()
import matplotlib.pyplot as plt
import seaborn as sns
import sys

# create path
sys.path.append(r"E:\machine_learning_environment\Tourism Project")
from machine_learning.supervised_learning.model.log_model import x_train,x_test,y_train,y_test
from model_hypertuning.logestic_hypertuning import best_model
from sklearn.metrics import accuracy_score

# change in C vs model performance
c = [0.1,0.3,0.5,0.7,1]
acc = []

for i in c:
    best_model.set_params(log_model__C=i)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    acc.append(accuracy_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
sns.lineplot(x=c,y=acc,marker="p",color="forestgreen")
plt.xlabel("C")
plt.ylabel("Accuracy")
plt.title("Change in C vs Model Performance")
plt.show()

# change in solver vs model performance
solver = ["lbfgs","liblinear","newton-cholesky","saga"]
acc = []

for s in solver:
    best_model.set_params(log_model__solver=s)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    acc.append(accuracy_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
sns.barplot(x=solver,y=acc,palette="ocean")
plt.xlabel("Solver")
plt.ylabel("Accuracy")
plt.title("Change in Solver vs Model Performnace")
plt.show()

# change in penalty vs model performance
penalty = ["l1","l2","elasticnet"]
acc = []

for p in penalty:
    best_model.set_params(log_model__penalty=p)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    acc.append(accuracy_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
sns.barplot(x=penalty,y=acc,palette="cividis")
plt.xlabel("Penalty")
plt.ylabel("Accuracy")
plt.title("Change in Penalty vs Model Performnace")
plt.show()

# change in max iterations vs model performance
max_iter = [500,1500,3000,5000,7500,10000]
acc = []

for m in max_iter:
    best_model.set_params(log_model__max_iter=m)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    acc.append(accuracy_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
sns.lineplot(x=max_iter,y=acc,color="orangered",marker="*",linestyle="--")
plt.xlabel("Max Iterartions")
plt.ylabel("Accuracy")
plt.title("Change in Max Iterations vs Model Performnace")
plt.show()

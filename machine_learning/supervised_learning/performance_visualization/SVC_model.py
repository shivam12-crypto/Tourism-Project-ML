import matplotlib.pyplot as plt
import seaborn as sns
import sys

# create path
sys.path.append(r"E:\machine_learning_environment\Tourism Project")
from machine_learning.supervised_learning.model.SVC import x_train,x_test,y_train,y_test
from machine_learning.supervised_learning.model_hypertuning.SVC_hypertuning import best_model
from sklearn.metrics import accuracy_score

# change in C vs model performance
c = [0.1,0.3,0.5,0.7,1]
acc = []

for i in c:
    best_model.set_params(svc__C=i)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    acc.append(accuracy_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
plt.plot(c,acc,linestyle="--",color="red",marker="p")
plt.xlabel("C")
plt.ylabel("Accuracy")
plt.title("Change in C vs Model Performance")
plt.show()

# change in kernel vs model performance
kernel = ["linear","poly","rbf","sigmoid"]
acc = []

for k in kernel:
    best_model.set_params(svc__kernel=k)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    acc.append(accuracy_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
sns.barplot(x=kernel,y=acc,palette="hls")
plt.xlabel("Kernel")
plt.ylabel("Accuracy")
plt.title("Change in Kernel vs Model Performance")
plt.show()

# change in max iterations vs model performance
max_iter = [500,1500,4000,7500,10000]
acc = []

for m in max_iter:
    best_model.set_params(svc__max_iter=m)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    acc.append(accuracy_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
plt.plot(max_iter,acc,color="cyan",marker="^")
plt.xlabel("Max Iterations")
plt.ylabel("Accuracy")
plt.title("Change in Max Iterations vs Model Performance")
plt.show()

# change in gamma vs model performance
gamma = ["auto","scale"]
acc = []

for g in gamma:
    best_model.set_params(svc__gamma=g)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    acc.append(accuracy_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
sns.barplot(x=gamma,y=acc,palette="flare")
plt.xlabel("Gamma")
plt.ylabel("Accuracy")
plt.title("Change in Gamma vs Model Performance")
plt.show()

# change in decision function shape vs model performance
df = ["ovo","ovr"]
acc = []

for d in df:
    best_model.set_params(svc__decision_function_shape=d)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    acc.append(accuracy_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
sns.barplot(x=df,y=acc,palette="cubehelix")
plt.xlabel("Decision Function Shape")
plt.ylabel("Accuracy")
plt.title("Change in Decision Function Shape vs Model Performance")
plt.show()
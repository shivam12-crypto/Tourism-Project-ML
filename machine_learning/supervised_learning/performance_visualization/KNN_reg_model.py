import matplotlib.pyplot as plt
import seaborn as sns
import sys

# create path
sys.path.append(r"E:\machine_learning_environment\Tourism Project")
from machine_learning.supervised_learning.model.KNN_reg import x_train,x_test,y_train,y_test
from machine_learning.supervised_learning.model_hypertuning.KNN_reg_hypertuning import best_model
from sklearn.metrics import root_mean_squared_error,r2_score

# change in neighbors vs model performance
neighbors = [5,10,15,20,25]
rmse = []
r2 = []

for n in neighbors:
    best_model.set_params(knn__n_neighbors=n)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    rmse.append(root_mean_squared_error(y_test,pred))
    r2.append(r2_score(y_test,pred))

# plot
fig,axes = plt.subplots(1,2,figsize=(12,5))
axes[0].plot(neighbors,rmse,color="aquamarine",marker="*")
axes[0].set_xlabel("Number of Neighbors")
axes[0].set_ylabel("Score")
axes[0].set_title("Root Mean Squared Error")

axes[1].plot(neighbors,r2,color="lightseagreen",marker="4")
axes[1].set_xlabel("Number of Neighbors")
axes[1].set_ylabel("Score")
axes[1].set_title("R2 Score")

plt.suptitle("Change in Neighbors vs Model Performance")
plt.tight_layout()
plt.show()

# change in metric vs model performance
metric = ["euclidean","manhattan","minkowski"]
rmse = []
r2 = []

for m in metric:
    best_model.set_params(knn__metric=m)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    rmse.append(root_mean_squared_error(y_test,pred))
    r2.append(r2_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
sns.barplot(x=metric,y=rmse,palette=sns.diverging_palette(145,300,s=60))
plt.xlabel("Metric")
plt.ylabel("Score")
plt.title("Root Mean Squared Error")

plt.subplot(1,2,2)
sns.barplot(x=metric,y=r2,palette="icefire")
plt.xlabel("Metric")
plt.ylabel("Score")
plt.title("R2 Score")

plt.suptitle("Change in Metric vs Model Performance")
plt.tight_layout()
plt.show()

# change in algorithm vs model performance
algo = ["auto","ball_tree","kd_tree","brute"]
rmse = []
r2 = []

for a in algo:
    best_model.set_params(knn__algorithm=a)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    rmse.append(root_mean_squared_error(y_test,pred))
    r2.append(r2_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
sns.barplot(x=algo,y=rmse,palette=sns.light_palette("gold"))
plt.xlabel("Algorithm")
plt.ylabel("Score")
plt.title("Root Mean Squared Error")

plt.subplot(1,2,2)
sns.barplot(x=algo,y=r2,palette="vlag")
plt.xlabel("Algorithm")
plt.ylabel("Score")
plt.title("R2 Score")

plt.suptitle("Change in Algorithm vs Model Performance")
plt.show()

# change in power vs model performance
power = [1,2]
rmse = []
r2 = []

for p in power:
    best_model.set_params(knn__p=p)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    rmse.append(root_mean_squared_error(y_test,pred))
    r2.append(r2_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
sns.barplot(x=power,y=rmse,palette="YlOrBr")
plt.xlabel("Power")
plt.ylabel("Score")
plt.title("Root Mean Squared Error")

plt.subplot(1,2,2)
sns.barplot(x=power,y=r2,palette="crest")
plt.xlabel("Power")
plt.ylabel("Score")
plt.title("R2 Score")

plt.suptitle("Change in Power vs Model Performance")
plt.show()

# change in weights vs model performance
weights = ["uniform","distance"]
rmse = []
r2 = []

for w in weights:
    best_model.set_params(knn__weights=w)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    rmse.append(root_mean_squared_error(y_test,pred))
    r2.append(r2_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
sns.barplot(x=weights,y=rmse,palette="cividis")
plt.xlabel("Weights")
plt.ylabel("Score")
plt.title("Root Mean Squared Error")

plt.subplot(1,2,2)
sns.barplot(x=weights,y=r2,palette="viridis")
plt.xlabel("weights")
plt.ylabel("Score")
plt.title("R2 Score")

plt.suptitle("Change in Power vs Model Performance")
plt.show()
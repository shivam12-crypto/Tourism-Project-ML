import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys

# create path
sys.path.append(r"E:\machine_learning_environment\Tourism Project")
from machine_learning.supervised_learning.model.ensemble_learning_clf import x_train,x_test,y_train,y_test
from machine_learning.supervised_learning.model_hypertuning.ensemble_learning_clf_hypertuning import best_model,result_best_df
from sklearn.metrics import accuracy_score

# model performance
plt.figure(figsize=(12,5))
sns.barplot(x=result_best_df["Model"],y=result_best_df["Accuracy Score"],palette=sns.light_palette("teal"),edgecolor="black")
plt.plot(result_best_df["Model"],result_best_df["Accuracy Score"],color="rosybrown",marker="o")
plt.xlabel("Model")
plt.ylabel("Accuracy Score")
plt.title("Model Performance")
plt.show()

# change in ccp_alpha vs model performance
alpha,acc_rf,acc_gd = [0,0.3,0.5,0.7,1],[],[]

for a in alpha:
    best_model["rf"].set_params(rf__ccp_alpha=a)
    best_model["gd_boost"].set_params(gd__ccp_alpha=a)
    best_model["rf"].fit(x_train,y_train)
    best_model["gd_boost"].fit(x_train,y_train)
    pred_rf = best_model["rf"].predict(x_test)
    pred_gd = best_model["gd_boost"].predict(x_test)
    acc_rf.append(accuracy_score(y_test,pred_rf))
    acc_gd.append(accuracy_score(y_test,pred_gd))

# plot
fig,axes = plt.subplots(1,2,figsize=(12,5))
axes[0].plot(alpha,acc_rf,color="cadetblue",marker="d")
axes[0].set_xlabel("CCP_Alpha")
axes[0].set_ylabel("Accuracy")
axes[0].set_title("Random Forest")

axes[1].plot(alpha,acc_gd,color="greenyellow",marker="*")
axes[1].set_xlabel("CCP_Alpha")
axes[1].set_ylabel("Accuracy")
axes[1].set_title("Gradient Boosting")

plt.suptitle("Change in CCP_Alpha vs Model Performance")
plt.tight_layout()
plt.show()

# change in n_estimors vs model performance
estimators,acc_rf,acc_gd,acc_ada = [50,100,150,200],[],[],[]

for e in estimators:
    best_model["rf"].set_params(rf__n_estimators=e)
    best_model["ada_boost"].set_params(ada__n_estimators=e)
    best_model["gd_boost"].set_params(gd__n_estimators=e)
    best_model["rf"].fit(x_train,y_train)
    best_model["gd_boost"].fit(x_train,y_train)
    best_model["ada_boost"].fit(x_train,y_train)
    pred_rf = best_model["rf"].predict(x_test)
    pred_gd = best_model["gd_boost"].predict(x_test)
    pred_ada = best_model["ada_boost"].predict(x_test)
    acc_rf.append(accuracy_score(y_test,pred_rf))
    acc_gd.append(accuracy_score(y_test,pred_gd))
    acc_ada.append(accuracy_score(y_test,pred_ada))

# plot
fig,axes = plt.subplots(1,3,figsize=(12,5))
axes[0].plot(estimators,acc_rf,color="steelblue",marker=">")
axes[0].set_xlabel("Estimators")
axes[0].set_ylabel("Accuracy")
axes[0].set_title("Random Forest")

axes[1].plot(estimators,acc_ada,color="dimgray",marker="P",linestyle="--")
axes[1].set_xlabel("Estimators")
axes[1].set_ylabel("Accuracy")
axes[1].set_title("Ada Boost")

axes[2].plot(estimators,acc_gd,color="gainsboro",marker="4",linestyle="-.")
axes[2].set_xlabel("Estimators")
axes[2].set_ylabel("Accuracy")
axes[2].set_title("Gradient Boosting")

plt.suptitle("Change in Number of Estimators vs Model Performance")
plt.tight_layout()
plt.show()    

# change in criterion vs model performance(randdom forest)
criterion,acc = ["gini","entropy"],[]

for c in criterion:
    best_model["rf"].set_params(rf__criterion=c)
    best_model["rf"].fit(x_train,y_train)
    pred = best_model["rf"].predict(x_test)
    acc.append(accuracy_score(y_test,pred))

# plot
plt.figure(figsize=(8,5))
sns.barplot(x=criterion,y=acc,palette="vlag")
plt.xlabel("Criterion")
plt.ylabel("Accuracy")
plt.title("Change in Criterion vs Model Performance(Random Forest)")
plt.show()

# change in criterion vs model performance(randdom forest)
criterion,acc = ["squared_error","friedman_mse"],[]

for c in criterion:
    best_model["gd_boost"].set_params(gd__criterion=c)
    best_model["gd_boost"].fit(x_train,y_train)
    pred = best_model["gd_boost"].predict(x_test)
    acc.append(accuracy_score(y_test,pred))

# plot
plt.figure(figsize=(8,5))
sns.barplot(x=criterion,y=acc,palette="Spectral")
plt.xlabel("Criterion")
plt.ylabel("Accuracy")
plt.title("Change in Criterion vs Model Performance(Grident Boosting)")
plt.show()

# change in learning rate vs model performance
rate,acc_gd,acc_ada = [0.05,0.1,0.15,0.2],[],[]

for r in rate:
    best_model["ada_boost"].set_params(ada__learning_rate=r)
    best_model["gd_boost"].set_params(gd__learning_rate=r)
    best_model["ada_boost"].fit(x_train,y_train)
    best_model["gd_boost"].fit(x_train,y_train)
    pred_ada = best_model["ada_boost"].predict(x_test)
    pred_gd = best_model["gd_boost"].predict(x_test)
    acc_ada.append(accuracy_score(y_test,pred_ada))
    acc_gd.append(accuracy_score(y_test,pred_gd))

# plot
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
sns.barplot(x=rate,y=acc_ada,palette="ocean")
plt.xlabel("Rate")
plt.ylabel("Accuracy")
plt.title("Ada Boost")

plt.subplot(1,2,2)
sns.barplot(x=rate,y=acc_gd,palette="Paired")
plt.xlabel("Rate")
plt.ylabel("Accuracy")
plt.title("Gradient Boosting")

plt.suptitle("Change in Learning Rate vs Model Performance")
plt.tight_layout()
plt.show()

# change in min samples split vs model performance
split,acc_rf,acc_gd = [2,4,6,8],[],[]

for s in split:
    best_model["rf"].set_params(rf__min_samples_split=s)
    best_model["gd_boost"].set_params(gd__min_samples_leaf=s)
    best_model["rf"].fit(x_train,y_train)
    best_model["gd_boost"].fit(x_train,y_train)
    pred_rf = best_model["rf"].predict(x_test)
    pred_gd = best_model["gd_boost"].predict(x_test)
    acc_rf.append(accuracy_score(y_test,pred_rf))
    acc_gd.append(accuracy_score(y_test,pred_gd))

# plot
fig,axes = plt.subplots(1,2,figsize=(12,5))
axes[0].plot(split,acc_rf,color="maroon",marker="<")
axes[0].set_xlabel("Split")
axes[0].set_ylabel("Accuracy")
axes[0].set_title("Random Forest")

axes[1].plot(split,acc_gd,color="navy",marker=">")
axes[1].set_xlabel("Split")
axes[1].set_ylabel("Accuracy")
axes[1].set_title("Gradient Boosting")

plt.suptitle("Change in Min Samples Split vs Model Performance")
plt.tight_layout()
plt.show()

# change in min smples leaf vs model
leaf,acc_rf,acc_gd = [1,3,5,7],[],[]

for l in leaf:
    best_model["rf"].set_params(rf__min_samples_leaf=l)
    best_model["gd_boost"].set_params(gd__min_samples_leaf=l)
    best_model["rf"].fit(x_train,y_train)
    best_model["gd_boost"].fit(x_train,y_train)
    pred_rf = best_model["rf"].predict(x_test)
    pred_gd = best_model["gd_boost"].predict(x_test)
    acc_rf.append(accuracy_score(y_test,pred_rf))
    acc_gd.append(accuracy_score(y_test,pred_gd))

# plot
fig,axes = plt.subplots(1,2,figsize=(12,5))
axes[0].plot(leaf,acc_rf,color="orangered",marker="*")
axes[0].set_xlabel("Leaf")
axes[0].set_ylabel("Accuracy")
axes[0].set_title("Random Forest")

axes[1].plot(leaf,acc_gd,color="goldenrod",marker="o")
axes[1].set_xlabel("Leaf")
axes[1].set_ylabel("Accuracy")
axes[1].set_title("Gradient Boosting")

plt.suptitle("Change in Min Samples leaf vs Model Performance")
plt.tight_layout()
plt.show()

# change in max leaf nodes vs model performance
nodes,acc_rf,acc_gd = [10,20,30,40],[],[]

for n in nodes:
    best_model["rf"].set_params(rf__max_leaf_nodes=n)
    best_model["gd_boost"].set_params(gd__max_leaf_nodes=n)
    best_model["rf"].fit(x_train,y_train)
    best_model["gd_boost"].fit(x_train,y_train)
    pred_rf = best_model["rf"].predict(x_test)
    pred_gd = best_model["gd_boost"].predict(x_test)
    acc_rf.append(accuracy_score(y_test,pred_rf))
    acc_gd.append(accuracy_score(y_test,pred_gd))

# plot
fig,axes = plt.subplots(1,2,figsize=(12,5))
axes[0].plot(nodes,acc_rf,color="springgreen",marker="P")
axes[0].set_xlabel("Nodes")
axes[0].set_ylabel("Accuracy")
axes[0].set_title("Random Forest")

axes[1].plot(nodes,acc_gd,color="olive",marker="d")
axes[1].set_xlabel("Nodes")
axes[1].set_ylabel("Accuracy")
axes[1].set_title("Gradient Boosting")

plt.suptitle("Change in Max Leaf Nodes vs Model Performance")
plt.tight_layout()
plt.show()

# change in max features vs model performance
features,acc_rf,acc_gd = ["sqrt","log2"],[],[]

for f in features:
    best_model["rf"].set_params(rf__max_features=f)
    best_model["gd_boost"].set_params(gd__max_features=f)
    best_model["rf"].fit(x_train,y_train)
    best_model["gd_boost"].fit(x_train,y_train)
    pred_rf = best_model["rf"].predict(x_test)
    pred_gd = best_model["gd_boost"].predict(x_test)
    acc_rf.append(accuracy_score(y_test,pred_rf))
    acc_gd.append(accuracy_score(y_test,pred_gd))

# plot
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
sns.barplot(x=features,y=acc_rf,palette="YlOrBr")
plt.xlabel("Features")
plt.ylabel("Accuracy")
plt.title("Random Forest")

plt.subplot(1,2,2)
sns.barplot(x=features,y=acc_gd,palette="husl")
plt.xlabel("Features")
plt.ylabel("Accuracy")
plt.title("Gradient Boosting")

plt.suptitle("Change in Max Features vs Model Performance")
plt.tight_layout()
plt.show()
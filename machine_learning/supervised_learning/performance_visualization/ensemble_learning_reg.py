import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys

# create path
sys.path.append(r"E:\machine_learning_environment\Tourism Project")
from machine_learning.supervised_learning.model.ensemble_learning_reg import x_train,x_test,y_train,y_test,x
from machine_learning.supervised_learning.model_hypertuning.ensemble_learning_reg_hypertuning import best_model,results_best_df
from sklearn.metrics import root_mean_squared_error,r2_score

# model performace
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
sns.barplot(x=results_best_df["Model"],y=results_best_df["RMSE"],palette="Set2")
plt.xlabel("Model")
plt.ylabel("Score")
plt.title("Root Mean Squared Error")

plt.subplot(1,2,2)
sns.barplot(x=results_best_df["Model"],y=results_best_df["R2 Score"],palette="deep")
plt.xlabel("Model")
plt.ylabel("Score")
plt.title("R2 Score")

plt.suptitle("Model Performance")
plt.tight_layout()
plt.show()

# feature importance(random forest)
features = x.columns
importance = best_model["random_forest"].named_steps["rf"].feature_importances_
idx = np.argsort(importance)[::-1][:11]
top_features = [(features[i],importance[i]) for i in idx if importance[i]>0]
top_features_df = pd.DataFrame(top_features,columns=["Feature","Importance"])
top_features_df

# plot
plt.figure(figsize=(12,5))
sns.barplot(x=top_features_df["Feature"],y=top_features_df["Importance"],palette=sns.diverging_palette(220,20),edgecolor="black")
plt.plot(top_features_df["Feature"],top_features_df["Importance"],marker="o",color="lavender")
plt.xlabel("Features")
plt.xticks(rotation=90)
plt.ylabel("Score")
plt.title("Feature Importance(Random Forest)")
plt.show()

# change in ccp_alpha vs model performance
alpha,r2_rf,r2_gd = [0,0.3,0.5,0.7,1],[],[]

for a in alpha:
    best_model["random_forest"].set_params(rf__ccp_alpha=a)
    best_model["gd_boost"].set_params(gd__ccp_alpha=a)
    best_model["random_forest"].fit(x_train,y_train)
    best_model["gd_boost"].fit(x_train,y_train)
    pred_rf = best_model["random_forest"].predict(x_test)
    pred_gd = best_model["gd_boost"].predict(x_test)
    r2_rf.append(r2_score(y_test,pred_rf))
    r2_gd.append(r2_score(y_test,pred_gd))

# plot
fig,axes = plt.subplots(1,2,figsize=(12,5))
axes[0].plot(alpha,r2_rf,color="red",marker="d")
axes[0].set_xlabel("CCP_Alpha")
axes[0].set_ylabel("Score")
axes[0].set_title("Random Forest")

axes[1].plot(alpha,r2_gd,color="sienna",marker="*")
axes[1].set_xlabel("CCP_Alpha")
axes[1].set_ylabel("Score")
axes[1].set_title("Gradient Boosting")

plt.suptitle("Change in CCP_Alpha vs Model Performance")
plt.tight_layout()
plt.show()

# change in n_estimors vs model performance
estimators,r2_rf,r2_gd,r2_ada = [50,100,150,200],[],[],[]

for e in estimators:
    best_model["random_forest"].set_params(rf__n_estimators=e)
    best_model["ada_boost"].set_params(ada__n_estimators=e)
    best_model["gd_boost"].set_params(gd__n_estimators=e)
    best_model["random_forest"].fit(x_train,y_train)
    best_model["gd_boost"].fit(x_train,y_train)
    best_model["ada_boost"].fit(x_train,y_train)
    pred_rf = best_model["random_forest"].predict(x_test)
    pred_gd = best_model["gd_boost"].predict(x_test)
    pred_ada = best_model["ada_boost"].predict(x_test)
    r2_rf.append(r2_score(y_test,pred_rf))
    r2_gd.append(r2_score(y_test,pred_gd))
    r2_ada.append(r2_score(y_test,pred_ada))

# plot
fig,axes = plt.subplots(1,3,figsize=(12,5))
axes[0].plot(estimators,r2_rf,color="mediumturquoise",marker=">")
axes[0].set_xlabel("Estimators")
axes[0].set_ylabel("Score")
axes[0].set_title("Random Forest")

axes[1].plot(estimators,r2_ada,color="aquamarine",marker="P",linestyle="--")
axes[1].set_xlabel("Estimators")
axes[1].set_ylabel("Score")
axes[1].set_title("Ada Boost")

axes[2].plot(estimators,r2_gd,color="slategray",marker="4",linestyle="-.")
axes[2].set_xlabel("Estimators")
axes[2].set_ylabel("Score")
axes[2].set_title("Gradient Boosting")

plt.suptitle("Change in Number of Estimators vs Model Performance")
plt.tight_layout()
plt.show()    

# change in criterion vs model performance(randdom forest)
criterion,r2_rf,r2_gd = ["squared_error","friedman_mse"],[],[]

for c in criterion:
    best_model["random_forest"].set_params(rf__criterion=c)
    best_model["gd_boost"].set_params(gd__criterion=c)
    best_model["random_forest"].fit(x_train,y_train)
    best_model["gd_boost"].fit(x_train,y_train)
    pred = best_model["random_forest"].predict(x_test)
    pred = best_model["gd_boost"].predict(x_test)
    r2_rf.append(r2_score(y_test,pred))
    r2_gd.append(r2_score(y_test,pred))

# plot
plt.figure(figsize=(8,5))
plt.subplot(1,2,1)
sns.barplot(x=criterion,y=r2_rf,palette="Blues")
plt.xlabel("Criterion")
plt.ylabel("Score")
plt.title("Random Forest")

plt.subplot(1,2,2)
sns.barplot(x=criterion,y=r2_gd,palette="YlOrBr")
plt.xlabel("Criterion")
plt.ylabel("Score")
plt.title("Gradient Boosting")

plt.suptitle("Change in Criterion vs Model Performance")
plt.tight_layout()
plt.show()

# change in learning rate vs model performance
rate,r2_gd,r2_ada = [0.05,0.1,0.15,0.2],[],[]

for r in rate:
    best_model["ada_boost"].set_params(ada__learning_rate=r)
    best_model["gd_boost"].set_params(gd__learning_rate=r)
    best_model["ada_boost"].fit(x_train,y_train)
    best_model["gd_boost"].fit(x_train,y_train)
    pred_ada = best_model["ada_boost"].predict(x_test)
    pred_gd = best_model["gd_boost"].predict(x_test)
    r2_ada.append(r2_score(y_test,pred_ada))
    r2_gd.append(r2_score(y_test,pred_gd))

# plot
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
sns.barplot(x=rate,y=r2_ada,palette=sns.light_palette("seagreen"))
plt.xlabel("Rate")
plt.ylabel("Score")
plt.title("Ada Boost")

plt.subplot(1,2,2)
sns.barplot(x=rate,y=r2_gd,palette="hls")
plt.xlabel("Rate")
plt.ylabel("Score")
plt.title("Gradient Boosting")

plt.suptitle("Change in Learning Rate vs Model Performance")
plt.tight_layout()
plt.show()

# change in min samples split vs model performance
split,r2_rf,r2_gd = [2,4,6,8],[],[]

for s in split:
    best_model["random_forest"].set_params(rf__min_samples_split=s)
    best_model["gd_boost"].set_params(gd__min_samples_leaf=s)
    best_model["random_forest"].fit(x_train,y_train)
    best_model["gd_boost"].fit(x_train,y_train)
    pred_rf = best_model["random_forest"].predict(x_test)
    pred_gd = best_model["gd_boost"].predict(x_test)
    r2_rf.append(r2_score(y_test,pred_rf))
    r2_gd.append(r2_score(y_test,pred_gd))

# plot
fig,axes = plt.subplots(1,2,figsize=(12,5))
axes[0].plot(split,r2_rf,color="steelblue",marker="^")
axes[0].set_xlabel("Split")
axes[0].set_ylabel("Score")
axes[0].set_title("Random Forest")

axes[1].plot(split,r2_gd,color="limegreen",marker="P")
axes[1].set_xlabel("Split")
axes[1].set_ylabel("Score")
axes[1].set_title("Gradient Boosting")

plt.suptitle("Change in Min Samples Split vs Model Performance")
plt.tight_layout()
plt.show()

# change in min smples leaf vs model
leaf,r2_rf,r2_gd = [1,3,5,7],[],[]

for l in leaf:
    best_model["random_forest"].set_params(rf__min_samples_leaf=l)
    best_model["gd_boost"].set_params(gd__min_samples_leaf=l)
    best_model["random_forest"].fit(x_train,y_train)
    best_model["gd_boost"].fit(x_train,y_train)
    pred_rf = best_model["random_forest"].predict(x_test)
    pred_gd = best_model["gd_boost"].predict(x_test)
    r2_rf.append(r2_score(y_test,pred_rf))
    r2_gd.append(r2_score(y_test,pred_gd))

# plot
fig,axes = plt.subplots(1,2,figsize=(12,5))
axes[0].plot(leaf,r2_rf,color="cyan",marker="*")
axes[0].set_xlabel("Leaf")
axes[0].set_ylabel("Score")
axes[0].set_title("Random Forest")

axes[1].plot(leaf,r2_gd,color="orangered",marker="o")
axes[1].set_xlabel("Leaf")
axes[1].set_ylabel("Score")
axes[1].set_title("Gradient Boosting")

plt.suptitle("Change in Min Samples leaf vs Model Performance")
plt.tight_layout()
plt.show()

# change in max leaf nodes vs model performance
nodes,r2_rf,r2_gd = [10,20,30,40],[],[]

for n in nodes:
    best_model["random_forest"].set_params(rf__max_leaf_nodes=n)
    best_model["gd_boost"].set_params(gd__max_leaf_nodes=n)
    best_model["random_forest"].fit(x_train,y_train)
    best_model["gd_boost"].fit(x_train,y_train)
    pred_rf = best_model["random_forest"].predict(x_test)
    pred_gd = best_model["gd_boost"].predict(x_test)
    r2_rf.append(r2_score(y_test,pred_rf))
    r2_gd.append(r2_score(y_test,pred_gd))

# plot
fig,axes = plt.subplots(1,2,figsize=(12,5))
axes[0].plot(nodes,r2_rf,color="seagreen",marker="P")
axes[0].set_xlabel("Nodes")
axes[0].set_ylabel("Score")
axes[0].set_title("Random Forest")

axes[1].plot(nodes,r2_gd,color="olivedrab",marker="d")
axes[1].set_xlabel("Nodes")
axes[1].set_ylabel("Score")
axes[1].set_title("Gradient Boosting")

plt.suptitle("Change in Max Leaf Nodes vs Model Performance")
plt.tight_layout()
plt.show()

# change in max features vs model performance
features,r2_rf,r2_gd = ["sqrt","log2"],[],[]

for f in features:
    best_model["random_forest"].set_params(rf__max_features=f)
    best_model["gd_boost"].set_params(gd__max_features=f)
    best_model["random_forest"].fit(x_train,y_train)
    best_model["gd_boost"].fit(x_train,y_train)
    pred_rf = best_model["random_forest"].predict(x_test)
    pred_gd = best_model["gd_boost"].predict(x_test)
    r2_rf.append(r2_score(y_test,pred_rf))
    r2_gd.append(r2_score(y_test,pred_gd))

# plot
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
sns.barplot(x=features,y=r2_rf,palette="Paired")
plt.xlabel("Features")
plt.ylabel("Score")
plt.title("Random Forest")

plt.subplot(1,2,2)
sns.barplot(x=features,y=r2_gd,palette=sns.light_palette("palegreen"))
plt.xlabel("Features")
plt.ylabel("Score")
plt.title("Gradient Boosting")

plt.suptitle("Change in Max Features vs Model Performance")
plt.tight_layout()
plt.show()
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys

# create path
sys.path.append(r"E:\machine_learning_environment\Tourism Project")
from machine_learning.supervised_learning.model.decision_tree_reg import x_train,x_test,y_train,y_test,num_cols,cat_cols
from machine_learning.supervised_learning.model_hypertuning.decision_tree_reg_hypertuning import best_model
from sklearn.tree import plot_tree
from sklearn.metrics import root_mean_squared_error,r2_score

# plot tree
ohe = best_model.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
cat_features = ohe.get_feature_names_out(cat_cols)
features = np.concatenate([num_cols,cat_features])

# plot
plt.figure(figsize=(25,5))
plot_tree(best_model.named_steps["dt"],feature_names=features,filled=True)
plt.title("Plot Tree")
plt.tight_layout()
plt.show()

# feature importance
importance = best_model.named_steps["dt"].feature_importances_
idx = np.argsort(importance)[::-1][:11]
top_features = [(features[i],importance[i]) for i in idx if importance[i]>0]
top_features_df = pd.DataFrame(top_features,columns=["Feature","Importance"])
top_features_df

# plot
plt.figure(figsize=(12,5))
sns.barplot(x=top_features_df["Feature"],y=top_features_df["Importance"],palette=sns.light_palette("crimson"))
plt.xlabel("Feature")
plt.xticks(rotation=90)
plt.ylabel("Score")
plt.title("Feature Importance")
plt.show()

# change in ccp_alpha vs model performance
alpha,rmse,r2 = [0,0.3,0.5,0.7,1],[],[]

for a in alpha:
    best_model.set_params(dt__ccp_alpha=a)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    rmse.append(root_mean_squared_error(y_test,pred))
    r2.append(r2_score(y_test,pred))

# plot
fig,axes = plt.subplots(1,2,figsize=(12,5))
axes[0].plot(alpha,rmse,color="chartreuse",marker="*")
axes[0].set_xlabel("CCP_Alpha")
axes[0].set_ylabel("Score")
axes[0].set_title("Root Mean Squared Error")

axes[1].plot(alpha,r2,color="greenyellow",marker="o")
axes[1].set_xlabel("CCP_Alpha")
axes[1].set_ylabel("Score")
axes[1].set_title("R2 Score")

plt.suptitle("Change in CCP_Alpha vs Model Performance")
plt.tight_layout()
plt.show()

# change in criterion vs model performance
criterion,rmse,r2 = ["squared_error","absolute_error","friedman_mse"],[],[]

for c in criterion:
    best_model.set_params(dt__criterion=c)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    rmse.append(root_mean_squared_error(y_test,pred))
    r2.append(r2_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
sns.barplot(x=criterion,y=rmse,palette="flare")
plt.xlabel("Criterion")
plt.ylabel("Score")
plt.title("Root Mean Squared Error")

plt.subplot(1,2,2)
sns.barplot(x=criterion,y=r2,palette="icefire")
plt.xlabel("Criterion")
plt.ylabel("Score")
plt.title("R2 Score")

plt.suptitle("Change in Criterion vs Model Performance")
plt.tight_layout()
plt.show()

# change in splitter vs model performance
split,rmse,r2 = ["best","random"],[],[]

for s in split:
    best_model.set_params(dt__splitter=s)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    rmse.append(root_mean_squared_error(y_test,pred))
    r2.append(r2_score(y_test,pred))

# plot
plt.figure(figsize=(8,5))
plt.subplot(1,2,1)
sns.barplot(x=split,y=rmse,palette="coolwarm")
plt.xlabel("Splitter")
plt.ylabel("Score")
plt.title("Root Mean Squared Error")

plt.subplot(1,2,2)
sns.barplot(x=split,y=r2,palette="Spectral")
plt.xlabel("Spitter")
plt.ylabel("Score")
plt.title("R2 Score")

plt.suptitle("Change in Splitter vs Model Performance")
plt.tight_layout()
plt.show()

# change in max depth vs model performance
depth,rmse,r2 = [3,5,7,9],[],[]

for d in depth:
    best_model.set_params(dt__max_depth=d)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    rmse.append(root_mean_squared_error(y_test,pred))
    r2.append(r2_score(y_test,pred))

# plot
fig,axes = plt.subplots(1,2,figsize=(12,5))
axes[0].plot(depth,rmse,color="coral",marker=">")
axes[0].set_xlabel("Max Depth")
axes[0].set_ylabel("Score")
axes[0].set_title("Root Mean Squared Error")

axes[1].plot(depth,r2,color="darkgoldenrod",marker="<")
axes[1].set_xlabel("Max Depth")
axes[1].set_ylabel("Score")
axes[1].set_title("R2 Score")

plt.suptitle("Change in Max Depth vs Model Performance")
plt.tight_layout()
plt.show()

# change in min samples split vs model performance
split,rmse,r2 = [2,4,6,8],[],[]

for s in split:
    best_model.set_params(dt__min_samples_split=s)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    rmse.append(root_mean_squared_error(y_test,pred))
    r2.append(r2_score(y_test,pred))

# plot
fig,axes = plt.subplots(1,2,figsize=(12,5))
axes[0].plot(split,rmse,color="yellowgreen",marker="d")
axes[0].set_xlabel("Min Samples Split")
axes[0].set_ylabel("Score")
axes[0].set_title("Root Mean Squared Error")

axes[1].plot(split,r2,color="palegreen",marker="P")
axes[1].set_xlabel("Min Samples Split")
axes[1].set_ylabel("Score")
axes[1].set_title("R2 Score")

plt.suptitle("Change in Min Samples Split vs Model Performance")
plt.tight_layout()
plt.show()

# change in min samples leaf vs model performance
leaf,rmse,r2 = [1,3,5,7],[],[]

for l in leaf:
    best_model.set_params(dt__min_samples_leaf=l)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    rmse.append(root_mean_squared_error(y_test,pred))
    r2.append(r2_score(y_test,pred))

# plot
fig,axes = plt.subplots(1,2,figsize=(12,5))
axes[0].plot(leaf,rmse,color="darkseagreen",marker="o")
axes[0].set_xlabel("Min Samples Leaf")
axes[0].set_ylabel("Score")
axes[0].set_title("Root Mean Squared Error")

axes[1].plot(leaf,r2,color="forestgreen",marker="p")
axes[1].set_xlabel("Min Samples Leaf")
axes[1].set_ylabel("Score")
axes[1].set_title("R2 Score")

plt.suptitle("Change in Min Samples Leaf vs Model Performance")
plt.tight_layout()
plt.show()

# change in max leaf nodes vs model performance
nodes,rmse,r2 = [10,20,30,40],[],[]

for n in nodes:
    best_model.set_params(dt__max_leaf_nodes=n)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    rmse.append(root_mean_squared_error(y_test,pred))
    r2.append(r2_score(y_test,pred))

# plot
fig,axes = plt.subplots(1,2,figsize=(12,5))
axes[0].plot(nodes,rmse,color="paleturquoise",marker="^")
axes[0].set_xlabel("Leaf Nodes")
axes[0].set_ylabel("Score")
axes[0].set_title("Root Mean Squared Error")

axes[1].plot(nodes,r2,color="crimson",marker="*")
axes[1].set_xlabel("Leaf Nodes")
axes[1].set_ylabel("Score")
axes[1].set_title("R2 Score")

plt.suptitle("Change in Max Leaf Nodes vs Model Performance")
plt.tight_layout()
plt.show()

# change in max features vs model performance
features,rmse,r2 = ["sqrt","log2"],[],[]

for f in features:
    best_model.set_params(dt__max_features=f)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    rmse.append(root_mean_squared_error(y_test,pred))
    r2.append(r2_score(y_test,pred))

# plot
plt.figure(figsize=(8,5))
plt.subplot(1,2,1)
sns.barplot(x=features,y=rmse,palette="vlag")
plt.xlabel("Features")
plt.ylabel("Score")
plt.title("Root Mean Squared Error")

plt.subplot(1,2,2)
sns.barplot(x=features,y=r2,palette=sns.dark_palette("crimson"))
plt.xlabel("Features")
plt.ylabel("Score")
plt.title("R2 Score")

plt.suptitle("Change in Max Features vs Model Performance")
plt.tight_layout()
plt.show()
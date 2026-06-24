import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys

# create path
sys.path.append(r"E:\machine_learning_environment\Tourism Project")
from machine_learning.supervised_learning.model.decision_tree_clf import x_train,x_test,y_train,y_test,num_cols,cat_cols
from machine_learning.supervised_learning.model_hypertuning.decision_tree_clf_hypertuning import best_model
from sklearn.tree import plot_tree
from sklearn.metrics import accuracy_score

# plot tree
ohe = best_model.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
cat_features = ohe.get_feature_names_out(cat_cols)
features = np.concatenate([num_cols,cat_features])

# plot
plt.figure(figsize=(25,5))
plot_tree(best_model.named_steps["dt"],feature_names=features,class_names=best_model.named_steps["dt"].classes_,filled=True)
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
sns.barplot(x=top_features_df["Feature"],y=top_features_df["Importance"],palette="crest",edgecolor="black")
plt.plot(top_features_df["Feature"],top_features_df["Importance"],color="orchid",marker="o")
plt.xlabel("Features")
plt.xticks(rotation=90)
plt.ylabel("Importance")
plt.title("Feature Importance")
plt.show()

# change in ccp_alpha vs model performance
alpha = [0,0.3,0.5,0.7,1]
acc = []

for a in alpha:
    best_model.set_params(dt__ccp_alpha=a)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    acc.append(accuracy_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
plt.plot(alpha,acc,color="gold",marker="<")
plt.xlabel("CCP_Alpha")
plt.ylabel("Accuracy")
plt.title("Change in CCP_Alpha vs Model Performance")
plt.show()

# change in criterion vs model performance
criterion = ["gini","entropy"]
acc = []

for c in criterion:
    best_model.set_params(dt__criterion=c)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    acc.append(accuracy_score(y_test,pred))

# plot
plt.figure(figsize=(8,5))
sns.barplot(x=criterion,y=acc,palette="rocket_r")
plt.xlabel("Criterion")
plt.ylabel("Accuracy")
plt.title("Change in Criterion vs Model Performance")
plt.show()

# change in max depth vs model performance
depth = [3,5,7,9]
acc = []

for d in depth:
    best_model.set_params(dt__max_depth=d)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    acc.append(accuracy_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
plt.plot(depth,acc,linestyle="--",color="salmon",marker="*")
plt.xlabel("Max Depth")
plt.ylabel("Accuracy")
plt.title("Change in Max Depth vs Model Performance")
plt.show()

# change in min samples split vs model performance
split = [2,4,6,8]
acc = []

for s in split:
    best_model.set_params(dt__min_samples_split=s)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    acc.append(accuracy_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
plt.plot(split,acc,linestyle="-.",color="olive",marker="P")
plt.xlabel("Min Samples Split")
plt.ylabel("Accuracy")
plt.title("Change in Min Samples Split vs Model Performance")
plt.show()

# change in min samples leaf vs model performance
leaf = [1,3,5,7,9]
acc = []

for l in leaf:
    best_model.set_params(dt__min_samples_leaf=l)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    acc.append(accuracy_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
plt.plot(leaf,acc,color="olivedrab",marker="p")
plt.xlabel("Min Samples Leaf")
plt.ylabel("Accuracy")
plt.title("Change in Min Samples Leaf vs Model Performance")
plt.show()

# change in max features vs model performance
features = ["sqrt","log2"]
acc = []

for f in features:
    best_model.set_params(dt__max_features=f)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    acc.append(accuracy_score(y_test,pred))

# plot
plt.figure(figsize=(8,5))
sns.barplot(x=features,y=acc,palette=sns.light_palette("turquoise"))
plt.xlabel("Max Features")
plt.ylabel("Accuracy")
plt.title("Change in Max Features vs Model Performance")
plt.show()

# change in leaf nodes vs model performance
nodes = [10,20,30,40]
acc = []

for n in nodes:
    best_model.set_params(dt__max_leaf_nodes=n)
    best_model.fit(x_train,y_train)
    pred = best_model.predict(x_test)
    acc.append(accuracy_score(y_test,pred))

# plot
plt.figure(figsize=(12,5))
plt.plot(nodes,acc,color="aqua",marker="o",linestyle="dotted")
plt.xlabel("Max Leaf Nodes")
plt.ylabel("Accuracy")
plt.title("Change in Max Leaf Nodes vs Model Performance")
plt.show()
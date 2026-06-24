from sklearn.ensemble import RandomForestClassifier,AdaBoostClassifier,GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score,classification_report

import pandas as pd
import sys
import warnings

# create path
sys.path.append(r"E:\machine_learning_environment\Tourism Project")
from data_cleaning.cleaning import data
from preprocessor.preprocess_pipeline import processing_pipeline
warnings.filterwarnings("ignore")

# setting features and targets
data.info()
x = data.drop(columns="Taken_product")
y = data["Taken_product"]

# train test split
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.3,random_state=42,stratify=y)
print("Train Size :", x_train.shape[0])
print("Test Size :", x_test.shape[0])

# identifying numerical and categorical features
num_cols = data.select_dtypes(include=["int","float"]).columns.tolist()
cat_cols = data.select_dtypes(include="object").drop(columns="Taken_product").columns.tolist()

print("Numerical Features :", num_cols)
print("Categorical Features :", cat_cols)

# creating preprocessor pipeline
preprocessor = processing_pipeline(num_cols,cat_cols)
preprocessor

# create baseline model
base_model = {
    "random_forest" : Pipeline(steps=[
        ("preprocessor",preprocessor),
        ("rf",RandomForestClassifier(random_state=42))
    ]),
    "ada_boost" : Pipeline(steps=[
        ("preprocessor",preprocessor),
        ("ada",AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1),random_state=42))
    ]),
    "gd_boost" : Pipeline(steps=[
        ("preprocessor",preprocessor),
        ("gd",GradientBoostingClassifier(random_state=42))
    ])
}

# model evaluation(base model)
result_ensenmble = []
for name,model in base_model.items():
    model.fit(x_train,y_train)
    pred = model.predict(x_test)
    acc = accuracy_score(y_test,pred)
    result_ensenmble.append((name,acc))

result_ensenmble_df = pd.DataFrame(result_ensenmble,columns=["Model","Accuracy"])
result_ensenmble_df

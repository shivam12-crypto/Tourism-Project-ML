from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor,AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import root_mean_squared_error,r2_score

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
x = data.drop(columns="Daily_Avg_mins_spend_on_traveling_page")
y = data["Daily_Avg_mins_spend_on_traveling_page"]

# train test split
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.3,random_state=42)
print("Train Size :", x_train.shape[0])
print("Test Size :", x_test.shape[0])

# identifying numerical and categorical features
num_cols = data.select_dtypes(include=["int","float"]).drop(columns="Daily_Avg_mins_spend_on_traveling_page").columns.tolist()
cat_cols = data.select_dtypes(include="object").columns.tolist()

print("Numerical Features :", num_cols)
print("Categorical Features :", cat_cols)

# creating preprocessor pipeline
preprocessor = processing_pipeline(num_cols,cat_cols)
preprocessor

# create baseline model
base_model = {
    "random_forest" : Pipeline(steps=[
        ("preprocessor",preprocessor),
        ("rf",RandomForestRegressor(random_state=42))
    ]),
    "ada_boost" : Pipeline(steps=[
        ("preprocessor",preprocessor),
        ("ada",AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=1),random_state=42))
    ]),
    "gd_boost" : Pipeline(steps=[
        ("preprocessor",preprocessor),
        ("gd",GradientBoostingRegressor(random_state=42))
    ])
}

# model evaluation(base model)
result_ensenmble = []
for name,model in base_model.items():
    model.fit(x_train,y_train)
    pred = model.predict(x_test)
    rmse = root_mean_squared_error(y_test,pred)
    r2 = r2_score(y_test,pred)
    result_ensenmble.append((name,rmse,r2))

result_ensenmble_df = pd.DataFrame(result_ensenmble,columns=["Model","RMSE","R2 Score"])
result_ensenmble_df
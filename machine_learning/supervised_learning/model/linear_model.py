from sklearn.linear_model import Ridge,Lasso,ElasticNet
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
x = data.drop(columns="Yearly_avg_view_on_travel_page")
y = data["Yearly_avg_view_on_travel_page"]

# train test split
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.3,random_state=42)
print("Train Size :", x_train.shape[0])
print("Test Size :", x_test.shape[0])

# identifying numerical and categorical features
num_cols = data.select_dtypes(include=["int","float"]).drop(columns="Yearly_avg_view_on_travel_page").columns.tolist()
cat_cols = data.select_dtypes(include="object").columns.tolist()

print("Numerical Features :", num_cols)
print("Categorical Features :", cat_cols)

# creating preprocessor pipeline
preprocessor = processing_pipeline(num_cols,cat_cols)
preprocessor

# creating baseline model
base_model = {
    "ridge" : Pipeline(steps=[
        ("preprocessor",preprocessor),
        ("ridge",Ridge(alpha=1))
    ]),
    "lasso" : Pipeline(steps=[
        ("preprocessor",preprocessor),
        ("lasso",Lasso(alpha=1))
    ]),
    "elastic" : Pipeline(steps=[
        ("preprocessor",preprocessor),
        ("elastic",ElasticNet(alpha=1,l1_ratio=0.5))
    ])
}

# model evaluation(base model)
result_linear = []
for name,model in base_model.items():
    model.fit(x_train,y_train)
    pred = model.predict(x_test)
    rmse = root_mean_squared_error(y_test,pred)
    r2 = r2_score(y_test,pred)
    result_linear.append((name,rmse,r2))

result_linear_df = pd.DataFrame(result_linear,columns=["Model","RMSE","R2 Score"])
result_linear_df


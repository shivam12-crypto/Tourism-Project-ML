from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import root_mean_squared_error,r2_score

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

# creating baseline model
base_model = Pipeline(steps=[
    ("preprocessor",preprocessor),
    ("knn",KNeighborsRegressor())
])
base_model.fit(x_train,y_train)

# model evaluation(base model)
pred = base_model.predict(x_test)
print("RMSE :", root_mean_squared_error(y_test,pred))
print("R2 Score :", r2_score(y_test,pred))
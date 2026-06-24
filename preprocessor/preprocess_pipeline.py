from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

import sys

# create path
sys.path.append(r"E:\machine_learning_environment\Tourism Project")
from data_cleaning.cleaning import data

# identifying numerical and categorical features
num_cols = data.select_dtypes(include=["int","float"]).columns.to_list()
cat_cols = data.select_dtypes(include="object").columns.to_list()

print("Numerical Features", num_cols)
print("Categorical Features :", cat_cols)

# creating preprocessor pipeline
def processing_pipeline(x,y):
    num_transformers = Pipeline(steps=[
        ("scaler",StandardScaler())
    ])
    cat_transformer = Pipeline(steps=[
        ("onehot",OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num",num_transformers,x),
        ("cat",cat_transformer,y)
    ])
    
    return preprocessor

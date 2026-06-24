from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score,classification_report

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

# creating baseline model
base_model = Pipeline(steps=[
    ("preprocessor",preprocessor),
    ("log_model",LogisticRegression())
])
base_model.fit(x_train,y_train)

# model evaluation(base model)
pred = base_model.predict(x_test)
print("Accuracy Score :", accuracy_score(y_test,pred))
print("\nClassifiaction Report :\n",classification_report(y_test,pred))
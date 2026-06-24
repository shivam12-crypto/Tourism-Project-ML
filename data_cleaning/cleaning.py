import pandas as pd

# load data
data = pd.read_csv(r"E:\machine_learning_environment\Tourism Project\data\Customer behaviour Tourism.csv")
data

# basic info
data.describe()
data.info()
data.isnull().sum()

# Cleaning Data
for i in data.columns:
    if data[i].dtypes != "str":
        data[i] = data[i].fillna(data[i].mean())
    else:
        data[i] = data[i].fillna(data[i].mode())

data.isnull().sum().sort_values(ascending=False)

data["yearly_avg_Outstation_checkins"].unique()
data["yearly_avg_Outstation_checkins"] = data["yearly_avg_Outstation_checkins"].replace("*","0")
data["yearly_avg_Outstation_checkins"] = data["yearly_avg_Outstation_checkins"].fillna(1)
data["yearly_avg_Outstation_checkins"] = data["yearly_avg_Outstation_checkins"].astype(int)
data.info()

data["following_company_page"].value_counts()
data["following_company_page"] = data["following_company_page"].replace("0","No")
data["following_company_page"] = data["following_company_page"].replace("1","Yes")
data["following_company_page"] = data["following_company_page"].replace("Yeso","Yes")
data["following_company_page"] = data["following_company_page"].fillna("No")
data["following_company_page"].value_counts()


data["preferred_device"] = data["preferred_device"].fillna("Tab")

data["preferred_location_type"] = data["preferred_location_type"].fillna("Beach")

# changing adult flag column data type
data["Adult_flag"].unique()
data["Adult_flag"] = data["Adult_flag"].astype(int)
data.info()

# changing members in family column entries
data["member_in_family"].unique()
data["member_in_family"] = data["member_in_family"].replace("Three","3")
data["member_in_family"] = data["member_in_family"].astype(int)
data.info()

# changing entries in rating column
data["travelling_network_rating"] = data["travelling_network_rating"].replace(10,5)
data["travelling_network_rating"].unique()

data.isnull().sum()

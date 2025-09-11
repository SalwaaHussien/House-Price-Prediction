import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor
from sklearn.preprocessing import LabelEncoder

train = pd.read_csv(r"C:\Users\salwa\Downloads\archive (4)\train.csv")
test = pd.read_csv(r"C:\Users\salwa\Downloads\archive (4)\test.csv")
sample_sub = pd.read_csv(r"C:\Users\salwa\Downloads\archive (4)\sample_submission.csv")

print("Train shape:", train.shape)
print("Test shape:", test.shape)
print("Sample submission shape:", sample_sub.shape)

target = "SalePrice"

x = train.drop(columns=[target])
y = train[target]

all_data = pd.concat([x, test], axis=0)

for col in all_data.columns:
    if all_data[col].dtype == "object":
        all_data[col] = all_data[col].fillna("Missing")
        le = LabelEncoder()
        all_data[col] = le.fit_transform(all_data[col])
    else:
        all_data[col] = all_data[col].fillna(all_data[col].median())

xprocessed = all_data.iloc[:len(x), :]
testprocessed = all_data.iloc[len(x):, :]


xtrain, xtest, ytrain, ytest = train_test_split(xprocessed, y,  test_size=0.2, random_state=42)

model = XGBRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=5,
    random_state=42)

model.fit(xtrain, ytrain)

y_pred = model.predict(xtest)

mse = mean_squared_error(ytest, y_pred)
rmse = np.sqrt(mse)
print("Validation RMSE:", rmse)


test_preds = model.predict(testprocessed)

submission = sample_sub.copy()
submission[target] = test_preds

submission.to_csv("submission.csv", index=False)
print("save submission.csv ")

import pandas as pd

df = pd.read_csv("dirty_cafe_sales.csv")
# print(df)

duplicate = df.duplicated().sum()
# print(duplicate)

df["Item"] = df["Item"].replace(["ERROR", "NaN", "UNKNOWN"], "Unknown Item")
df["Item"] = df["Item"].fillna(value="Unknown Item")
# print(df["Item"].isin(values=["ERROR"]).sum())

# print(df)
# print(df.to_string())

df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
df["Price Per Unit"] = pd.to_numeric(df["Price Per Unit"], errors="coerce")
df["Total Spent"] = pd.to_numeric(df["Total Spent"], errors="coerce")
df["Transaction Date"] = pd.to_datetime(df["Transaction Date"], errors="coerce")


df["Quantity"] = df["Quantity"].fillna(df["Total Spent"] / df["Price Per Unit"])
df["Price Per Unit"] = df["Price Per Unit"].fillna(df["Total Spent"] / df["Quantity"])
df["Total Spent"] = df["Total Spent"].fillna(df["Price Per Unit"] * df["Quantity"])

df["Payment Method"] = df["Payment Method"].replace(["ERROR", "NaN", "UNKNOWN"], "Unknown Method")
df["Payment Method"] = df["Payment Method"].fillna(value="Unknown Method")

df["Location"] = df["Location"].replace(["ERROR", "NaN", "UNKNOWN"], "Unknown Location")
df["Location"] = df["Location"].fillna(value="Unknown Location")
# print(df["Transaction Date"].value_counts(dropna=False))
# print(df["Transaction Date"].dtype)
# print(df[df["Total Spent"].isna()][
#     ["Item", "Quantity", "Price Per Unit", "Total Spent"]
# ])


price_map = {
    "Cake": 3.0,
    "Coffee": 2.0,
    "Cookie": 1.0,
    "Juice": 3.0,
    "Salad": 5.0,
    "Sandwich": 4.0,
    "Smoothie": 4.0,
    "Tea": 1.5
}

df["Price Per Unit"] = df["Price Per Unit"].fillna(
    df["Item"].map(price_map)
)
# print(df.groupby("Item")["Price Per Unit"].value_counts(dropna=False))

item_count = df.groupby("Item")["Quantity"].sum()
# print(item_count)

item_revenue = df.groupby("Item")["Total Spent"].sum()
# print(item_revenue)

payment = df.groupby("Payment Method")["Transaction ID"].count()
# print(payment)

location = df.groupby("Location")["Transaction ID"].count()
# print(location)

payment = df.groupby("Payment Method")["Total Spent"].mean()
# print(payment)

df["Transaction Date"] = pd.to_datetime(df["Transaction Date"], errors="coerce")
# print(df["Transaction Date"])
df["Month"] = df["Transaction Date"].dt.month
# print(df["Month"].sort_values(ascending=True))

# print(df.isna())

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import recall_score, accuracy_score, f1_score, r2_score, mean_absolute_error, precision_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder

df_model = df.dropna(subset=["Total Spent"])

df_model["Quantity"] = df_model["Quantity"].fillna(
    df_model["Total Spent"] / df_model["Price Per Unit"]
)

df_model= df_model.dropna(subset=["Quantity", "Price Per Unit"])

# print(df_model.isna().sum())

# print(df_model[
#     df_model["Quantity"].isna() | df_model["Price Per Unit"].isna()
# ][["Item", "Quantity", "Price Per Unit", "Total Spent"]])
x = df_model[["Item","Payment Method","Location"]]

df_model["High Value"] = (df_model["Total Spent"] >= 10).astype("int")

y = df_model["High Value"]

x_train , x_test, y_train , y_test = train_test_split(
    x , y , random_state=1 , train_size=0.8
)

preprocessor = ColumnTransformer(
    transformers=[
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output= False), ["Item", "Payment Method","Location"]),
        # ("scaler", StandardScaler(), ["Quantity","Price Per Unit"])
    ]
)

logistic_model = Pipeline([
    ("preprocessor", preprocessor),
    ("logistic", LogisticRegression())
])

logistic_params = {
    "logistic__C": [0.01, 0.1, 1, 10, 100]
}

logistic_grid = GridSearchCV(
    logistic_model, param_grid= logistic_params, cv=5
)

logistic_grid.fit(x_train, y_train)
predict = logistic_grid.predict(x_test)

print("Model Name: Logistic Regression")
print(logistic_grid.best_params_)
print(logistic_grid.best_score_)
# print(predict)
# print(y_test)
accuracy = accuracy_score(y_test, predict)
precision = precision_score(y_test, predict)
recall = recall_score(y_test, predict)
f1 = f1_score(y_test, predict)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)
print('________________________________________________')

knn_model = Pipeline([
    ("preprocessor", preprocessor),
    ("knn", KNeighborsClassifier())
])

knn_params = {
    "knn__n_neighbors" : [1,2,3,4,5],
    "knn__leaf_size" : [10,1,5, 12]
}

knn_grid = GridSearchCV(
    knn_model, param_grid= knn_params, cv=5
)

knn_grid.fit(x_train, y_train)
predict = knn_grid.predict(x_test)
print("Model Name: KNN")
print(knn_grid.best_params_)
print(knn_grid.best_score_)
# print(predict)
# print(y_test)
accuracy = accuracy_score(y_test, predict)
precision = precision_score(y_test, predict)
recall = recall_score(y_test, predict)
f1 = f1_score(y_test, predict)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)
print('________________________________________________')

rf_model = Pipeline([
    ("preprocessor", preprocessor),
    ("rf", RandomForestClassifier(random_state=1))
])

rf_params = {
    "rf__n_estimators": [50, 100],
    "rf__max_depth": [5, 10],
    "rf__min_samples_split": [2, 5]
}

rf_grid = GridSearchCV(
    rf_model,
    param_grid=rf_params,
    cv=5,
    n_jobs=-1,
    verbose=1
)

rf_grid.fit(x_train, y_train)
predict = rf_grid.predict(x_test)
print("Model Name: RandomForest")
print(rf_grid.best_params_)
print(rf_grid.best_score_)
# print(predict)
# print(y_test)
accuracy = accuracy_score(y_test, predict)
precision = precision_score(y_test, predict)
recall = recall_score(y_test, predict)
f1 = f1_score(y_test, predict)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)
print('________________________________________________')

tree_model = Pipeline([
    ("preprocessor", preprocessor),
    ("tree", DecisionTreeClassifier(random_state=1))
])

tree_params = {
    "tree__max_depth": [None, 3, 5, 10, 20],
    "tree__min_samples_split": [2, 5, 10],
    "tree__min_samples_leaf": [1, 2, 4],
    "tree__max_leaf_nodes": [None, 10, 20, 40]
}

tree_grid = GridSearchCV(
    tree_model, param_grid= tree_params, cv=5
)

tree_grid.fit(x_train, y_train)
predict = tree_grid.predict(x_test)
print("Model Name: DecisionTree")
print(tree_grid.best_params_)
print(tree_grid.best_score_)
# print(predict)
# print(y_test)
accuracy = accuracy_score(y_test, predict)
precision = precision_score(y_test, predict)
recall = recall_score(y_test, predict)
f1 = f1_score(y_test, predict)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)
print('________________________________________________')

models = {
    "logistic":logistic_model,
    "knn": knn_model,
    "rf": rf_model,
    "tree": tree_model,
}

for name , model in models.items():
    model.fit(x_train, y_train)
    predict = model.predict(x_test)
    print(f"Model Name: {name}")
    # print(predict)
    # print(y_test)
    accuracy = accuracy_score(y_test, predict)
    precision = precision_score(y_test, predict)
    recall = recall_score(y_test, predict)
    f1 = f1_score(y_test, predict)

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1:", f1)
    print('________________________________________________')

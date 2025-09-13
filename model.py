import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

data = pd.read_csv('boston.csv')
data.columns = data.columns.str.strip()

X = data.drop(['medv', data.columns[0]], axis=1)  # Drop medv and the first ID column
y = data['medv']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

features = X.columns.tolist()

user_input = []
print("Enter values for the following features:")
for feat in features:
    val = float(input(f"{feat}: "))
    user_input.append(val)

user_df = pd.DataFrame([user_input], columns=features)

predicted_medv = model.predict(user_df)
print(f"\nPredicted medv: {predicted_medv[0]:.2f}")

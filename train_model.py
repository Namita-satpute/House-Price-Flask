import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load Dataset
df = pd.read_csv("house_price.csv")

# Features
X = df[['Area', 'Bedrooms', 'Bathrooms', 'Age']]

# Target
y = df['Price']

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y
)

# Create Model
model = LinearRegression()

# Train Model
model.fit(X_train, y_train)

# Prediction
prediction = model.predict(X_test)

# Evaluation
print("R2 Score :", r2_score(y_test, prediction))
print("MSE :", mean_squared_error(y_test, prediction))

# Save Model
pickle.dump(model, open("linear_model.pkl", "wb"))

print("Model Saved Successfully!")
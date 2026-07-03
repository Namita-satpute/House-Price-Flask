from flask import Flask, render_template, request
import pickle
import numpy as np

# Create Flask App
app = Flask(__name__)

# Load Model
model = pickle.load(open("linear_model.pkl", "rb"))

# Home Page
@app.route("/")
def home():
    return render_template("index.html")


# Prediction
@app.route("/predict", methods=["POST"])
def predict():

    area = float(request.form["area"])
    bedrooms = float(request.form["bedrooms"])
    bathrooms = float(request.form["bathrooms"])
    age = float(request.form["age"])

    data = np.array([[area, bedrooms, bathrooms, age]])

    prediction = model.predict(data)

    return render_template(
        "index.html",
        prediction=f"Predicted House Price = ₹ {prediction[0]:,.0f}"
    )


if __name__ == "__main__":
    app.run(debug=True)
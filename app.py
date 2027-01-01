from flask import Flask, render_template, request
import pickle
import pandas as pd
import os

app = Flask(__name__)

# Load the trained Logistic Regression model
model_path = os.path.join(
    os.path.dirname(__file__),
    "Logistic Regression.pkl"
)

with open(model_path, "rb") as file:
    model = pickle.load(file)


# Exact order of training dataset features
features = [
    "Gender",
    "age",
    "education",
    "currentSmoker",
    "cigsPerDay",
    "BPMeds",
    "prevalentStroke",
    "prevalentHyp",
    "diabetes",
    "totChol",
    "sysBP",
    "diaBP",
    "BMI",
    "heartRate",
    "glucose"
]


@app.route("/")
def home():

    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Collect the 15 input values
        input_values = [
            int(request.form["Gender"]),
            float(request.form["age"]),
            int(request.form["education"]),
            int(request.form["currentSmoker"]),
            float(request.form["cigsPerDay"]),
            int(request.form["BPMeds"]),
            int(request.form["prevalentStroke"]),
            int(request.form["prevalentHyp"]),
            int(request.form["diabetes"]),
            float(request.form["totChol"]),
            float(request.form["sysBP"]),
            float(request.form["diaBP"]),
            float(request.form["BMI"]),
            float(request.form["heartRate"]),
            float(request.form["glucose"])
        ]

        # Convert inputs into a DataFrame
        input_data = pd.DataFrame(
            [input_values],
            columns=features
        )

        # Predict using Logistic Regression
        prediction = model.predict(input_data)[0]

        probability = None

        # Calculate positive-class probability
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_data)[0]

            positive_index = list(model.classes_).index(1)

            probability = round(
                probabilities[positive_index] * 100, 2
            )

        # Display prediction result
        if prediction == 1:

            prediction_title = "Positive Prediction"

            prediction_text = (
                "The model predicted target class 1."
            )

        else:

            prediction_title = "Negative Prediction"

            prediction_text = (
                "The model predicted target class 0."
            )

        return render_template(
            "index.html",
            prediction_title=prediction_title,
            prediction_text=prediction_text,
            probability=probability
        )

    except Exception as e:

        return render_template(
            "index.html",
            error="Error occurred: " + str(e)
        )


if __name__ == "__main__":

    app.run(debug=True)

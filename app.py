from flask import Flask, render_template, request
import joblib
import numpy as np


# -----------------------------------
# Create Flask App
# -----------------------------------

app = Flask(__name__)


# -----------------------------------
# Load Trained Model
# -----------------------------------

model_data = joblib.load("model/credit_risk_model.pkl")

model = model_data["model"]
label_encoder = model_data["label_encoder"]
features = model_data["features"]


# -----------------------------------
# Home Page
# -----------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# -----------------------------------
# Prediction
# -----------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Get values from form

        age = float(request.form["Age"])

        annual_income = float(
            request.form["Annual_Income"]
        )

        credit_limit = float(
            request.form["Credit_Limit"]
        )

        credit_utilization = float(
            request.form["Credit_Utilization"]
        )

        late_payments = float(
            request.form["Late_Payments"]
        )

        outstanding_balance = float(
            request.form["Outstanding_Balance"]
        )

        loan_amount = float(
            request.form["Loan_Amount"]
        )

        credit_history = float(
            request.form["Credit_History"]
        )

        employment_years = float(
            request.form["Employment_Years"]
        )


        # -----------------------------------
        # Arrange Input in Same Order
        # -----------------------------------

        input_data = np.array([[
            age,
            annual_income,
            credit_limit,
            credit_utilization,
            late_payments,
            outstanding_balance,
            loan_amount,
            credit_history,
            employment_years
        ]])


        # -----------------------------------
        # Make Prediction
        # -----------------------------------

        prediction = model.predict(input_data)

        # Convert prediction back to Risk label

        risk = label_encoder.inverse_transform(
            prediction
        )[0]


        # -----------------------------------
        # Probability
        # -----------------------------------

        probabilities = model.predict_proba(input_data)

        confidence = max(probabilities[0]) * 100


        # -----------------------------------
        # Display Result
        # -----------------------------------

        return render_template(
            "index.html",
            prediction=risk,
            confidence=round(confidence, 2)
        )


    except Exception as e:

        return render_template(
            "index.html",
            error=str(e)
        )


# -----------------------------------
# Run Application
# -----------------------------------

if __name__ == "__main__":
    app.run(debug=True)
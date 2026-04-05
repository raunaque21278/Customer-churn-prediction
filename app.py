from flask import Flask, request, render_template
import pickle
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# Load model
model = pickle.load(open("model/customer_churn_model.pkl", "rb"))

# Feature order (VERY IMPORTANT)
columns = [
    'gender','SeniorCitizen','Partner','Dependents','tenure',
    'PhoneService','MultipleLines','InternetService',
    'OnlineSecurity','OnlineBackup','DeviceProtection',
    'TechSupport','StreamingTV','StreamingMovies',
    'Contract','PaperlessBilling','PaymentMethod',
    'MonthlyCharges','TotalCharges'
]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = [float(x) for x in request.form.values()]
        final_input = pd.DataFrame([data], columns=columns)

        prediction = model.predict(final_input)[0]
        prob = model.predict_proba(final_input)[0][1]

        result = "Customer will churn " if prediction == 1 else "Customer will stay "

        return render_template(
            "index.html",
            prediction_text=result,
            probability=round(prob, 2)
        )
    except Exception as e:
        return str(e)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
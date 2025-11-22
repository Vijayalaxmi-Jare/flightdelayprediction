from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model & scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# ---------------- HOME PAGE ---------------- #
@app.route("/")
def home():
    # This will render templates/index.html
    return render_template("index.html")


# ---------------- PREDICTION API ---------------- #
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # Convert to DataFrame
        df = pd.DataFrame([data])

        # Scale inputs
        X = scaler.transform(df)

        # Predict
        prediction = model.predict(X)[0]

        # Convert to label
        status = "Delayed" if int(prediction) == 1 else "On Time"

        # Return JSON response
        return jsonify({
            "prediction": int(prediction),
            "status": status
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


# ---------------- RUN FLASK ---------------- #
if __name__ == "__main__":
    app.run(debug=True)

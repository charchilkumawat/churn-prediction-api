from flask import Flask, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

# Load model (ensure file same folder me ho)
model = joblib.load("best_churn_model.pkl")

@app.route("/")
def home():
    return "Churn Prediction API Running"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    # JSON ko DataFrame me convert karo
    df = pd.DataFrame([data])

    # Prediction karo
    prediction = model.predict(df)

    return jsonify({
        "prediction": int(prediction[0])
    })

if __name__ == "__main__":
    app.run(debug=True)

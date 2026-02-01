from flask import Flask, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)


model = joblib.load("best_churn_model.pkl")

@app.route("/")
def home():
    return "Churn Prediction API Running"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    
    df = pd.DataFrame([data])

   
    prediction = model.predict(df)

    return jsonify({
        "prediction": int(prediction[0])
    })

if __name__ == "__main__":
    app.run(debug=True)

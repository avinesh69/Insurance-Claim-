from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("insurance_model.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    
    data = request.json
    
    age = data["age"]
    claim_amount = data["claim_amount"]
    past_claims = data["past_claims"]
    
    prediction = model.predict([[age, claim_amount, past_claims]])
    
    if prediction[0] == 1:
        result = "Approved"
    else:
        result = "Rejected"
        
    return jsonify({"prediction": result})

app.run()
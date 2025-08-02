from flask import Flask, request, jsonify
from flask_cors import CORS
import xgboost as xgb
import numpy as np
import joblib

# Load the model and scaler
model = xgb.XGBClassifier()
model.load_model("xgb_unsw_nb15_top16.json")
scaler = joblib.load("scaler.joblib")  # Load your saved scaler

app = Flask(__name__)
CORS(app)

# Home route (optional, just shows message)
@app.route('/')
def index():
    return '✅ Flask server is running. Use POST /predict to get predictions.'

# Prediction endpoint
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    # Feature order
    feature_order = [
        'ct_dst_sport_ltm', 'sttl', 'swin', 'proto', 'ct_dst_src_ltm',
        'ct_state_ttl', 'dbytes', 'tcprtt', 'smean', 'service',
        'ct_srv_dst'
    ]

    try:
        input_data = [data[feature] for feature in feature_order]
        input_scaled = scaler.transform([input_data])
        prediction = model.predict(input_scaled)[0]
        return jsonify({'prediction': int(prediction)})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)

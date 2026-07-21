from flask import Flask, request, jsonify, send_file
import joblib
import numpy as np
import pandas as pd
import os

app = Flask(__name__)


#  LOAD FILES (AUTO DETECT)

BASE_PATH = os.path.join(os.getcwd(), "Phase_2")

model = joblib.load(os.path.join(BASE_PATH, "best_model.pkl"))

# Optional (if exists)
scaler_path = os.path.join(BASE_PATH, "scaler.pkl")
encoder_path = os.path.join(BASE_PATH, "label_encoder.pkl")

scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
label_encoder = joblib.load(encoder_path) if os.path.exists(encoder_path) else None

label_map = {
    0: "No Fatalities",
    1: "Low",
    2: "Medium",
    3: "High"
}


#  HOME

@app.route("/")
def home():
    return send_file("index.html")



#  SINGLE PREDICTION

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json

        features = np.array([[
            float(data["aircraft_type"]),
            float(data["operator"]),
            float(data["year"]),
            float(data["month"])
        ]])

        # Apply scaler if exists
        if scaler:
            features = scaler.transform(features)

        pred = model.predict(features)[0]
        probs = model.predict_proba(features)[0]

        return jsonify({
            "prediction": int(pred),
            "label": label_map[int(pred)],
            "probabilities": probs.tolist()
        })

    except Exception as e:
        return jsonify({"error": str(e)})


#  CSV BULK PREDICTION

@app.route("/upload", methods=["POST"])
def upload():
    try:
        file = request.files["file"]

        df = pd.read_csv(file)

        required_cols = ["aircraft_type_enc", "operator_enc", "year", "month"]

        if not all(col in df.columns for col in required_cols):
            return jsonify({"error": f"CSV must contain: {required_cols}"})

        X = df[required_cols]

        if scaler:
            X = scaler.transform(X)

        preds = model.predict(X)

        df["Predicted_Severity"] = preds
        df["Predicted_Label"] = df["Predicted_Severity"].map(label_map)

        output_file = "Phase_3_predictions.csv"
        df.to_csv(output_file, index=False)

        return send_file(output_file, as_attachment=True)

    except Exception as e:
        return jsonify({"error": str(e)})



#  RUN

if __name__ == "__main__":
    app.run(debug=True)
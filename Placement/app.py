from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# ---------- Model Load karne ka safe way ----------
model_file = 'model.pkl'

if os.path.exists(model_file) and os.path.getsize(model_file) > 0:
    # Model + scaler tuple load karo
    with open(model_file, 'rb') as f:
        clf, scaler = pickle.load(f)
else:
    clf = None
    scaler = None
    print("Warning: model.pkl file missing ya empty hai. Prediction kaam nahi karega.")

# ---------- Home Route ----------
@app.route('/')
def home():
    return render_template('index.html')

# ---------- Predict Route ----------
@app.route('/predict', methods=['POST'])
def predict():
    if clf is None or scaler is None:
        return render_template('index.html', prediction="Model not loaded! Check model.pkl.")

    try:
        # Form se inputs le rahe
        cgpa = float(request.form['cgpa'])
        iq = float(request.form['iq'])
        input_data = np.array([[cgpa, iq]])

        # Scale input
        input_scaled = scaler.transform(input_data)

        # Predict
        result = clf.predict(input_scaled)
        return render_template('index.html', prediction=result[0])
    except Exception as e:
        return render_template('index.html', prediction=f"Error: {str(e)}")

# ---------- Run App ----------
if __name__ == "__main__":
    app.run(debug=True)
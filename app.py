from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model and metadata
model_data = joblib.load('heart_model.joblib')
model = model_data['model']
accuracy = model_data['accuracy']
model_name = model_data['model_name']

# Form fields and options
FIELDS = [
    ('age', 'Age', 'number'),
    ('sex', 'Sex', 'select', [('1', 'Male'), ('0', 'Female')]),
    ('cp', 'Chest Pain Type', 'select', [('1', 'Typical Angina'), ('2', 'Atypical Angina'), ('3', 'Non-anginal Pain'), ('4', 'Asymptomatic')]),
    ('trestbps', 'Resting Blood Pressure', 'number'),
    ('chol', 'Cholesterol', 'number'),
    ('fbs', 'Fasting Blood Sugar > 120 mg/dl', 'select', [('1', 'True'), ('0', 'False')]),
    ('restecg', 'Rest ECG', 'select', [('0', 'Normal'), ('1', 'ST-T Abnormality'), ('2', 'Left Ventricular Hypertrophy')]),
    ('thalach', 'Max Heart Rate', 'number'),
    ('exang', 'Exercise Induced Angina', 'select', [('1', 'Yes'), ('0', 'No')]),
    ('oldpeak', 'Oldpeak', 'number', 'step="0.1"'),
    ('slope', 'Slope', 'select', [('1', 'Upsloping'), ('2', 'Flat'), ('3', 'Downsloping')]),
    ('ca', 'Major Vessels (0-3)', 'number'),
    ('thal', 'Thalassemia', 'select', [('3', 'Normal'), ('6', 'Fixed Defect'), ('7', 'Reversible Defect')]),
]

@app.route('/')
def home():
    return render_template('home.html', accuracy=accuracy, model_name=model_name)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        # Collect form data
        input_data = []
        for field in FIELDS:
            key = field[0]
            value = request.form.get(key)
            if value is None or value == '':
                return render_template('predict.html', fields=FIELDS, error=f"Please fill in the {field[1]} field.")
            input_data.append(value)
        # Redirect to result
        return render_template('result.html', input_data=input_data)
    return render_template('predict.html', fields=FIELDS)

@app.route('/result', methods=['POST'])
def result():
    input_dict = {}
    error = None
    # Define numeric field ranges (min, max)
    numeric_ranges = {
        'age': (1, 120),
        'trestbps': (50, 300),
        'chol': (50, 700),
        'thalach': (30, 250),
        'oldpeak': (0, 10),
        'ca': (0, 3)
    }
    # List of all features in order
    feature_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
    for field in FIELDS:
        value = request.form.get(field[0])
        if value is None or value == '':
            return render_template('predict.html', fields=FIELDS, error=f"Please fill in the {field[1]} field.")
        # Validate numeric fields
        if field[2] == 'number':
            try:
                val = float(value)
                # Range check if defined
                if field[0] in numeric_ranges:
                    min_v, max_v = numeric_ranges[field[0]]
                    if not (min_v <= val <= max_v):
                        return render_template('predict.html', fields=FIELDS, error=f"{field[1]} must be between {min_v} and {max_v}.")
                # For 'ca', must be integer 0-3
                if field[0] == 'ca' and not val.is_integer():
                    return render_template('predict.html', fields=FIELDS, error="Major Vessels (ca) must be an integer between 0 and 3.")
            except ValueError:
                return render_template('predict.html', fields=FIELDS, error=f"{field[1]} must be a valid number.")
        input_dict[field[0]] = value
    # Convert types for DataFrame
    df_dict = {
        'age': int(input_dict['age']),
        'sex': int(input_dict['sex']),
        'cp': int(input_dict['cp']),
        'trestbps': float(input_dict['trestbps']),
        'chol': float(input_dict['chol']),
        'fbs': int(input_dict['fbs']),
        'restecg': int(input_dict['restecg']),
        'thalach': float(input_dict['thalach']),
        'exang': int(input_dict['exang']),
        'oldpeak': float(input_dict['oldpeak']),
        'slope': int(input_dict['slope']),
        'ca': float(input_dict['ca']),
        'thal': int(input_dict['thal'])
    }
    X = pd.DataFrame([df_dict], columns=feature_names)
    prob = model.predict_proba(X)[0][1]
    risk = 'High Risk' if prob >= 0.5 else 'Low Risk'
    color = 'danger' if prob >= 0.5 else 'success'
    return render_template('result.html', probability=prob*100, risk=risk, color=color)

if __name__ == '__main__':
    app.run(debug=True)

from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import os

app = Flask(__name__)

MODEL_PATH   = 'salary_model.pkl'
COLUMNS_PATH = 'model_columns.pkl'

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Jalankan model.py terlebih dahulu.")

model   = joblib.load(MODEL_PATH)
columns = joblib.load(COLUMNS_PATH)

COUNTRIES  = ['Australia','Brazil','Canada','France','Germany',
               'India','Japan','Netherlands','Singapore','UAE','UK','USA']
JOB_ROLES  = ['AI Engineer','Computer Vision Engineer','Data Analyst',
               'Data Scientist','Machine Learning Engineer','NLP Engineer',
               'Research Scientist','Software Engineer AI']
EXP_LEVELS = ['Entry','Mid','Senior','Lead']
EXP_ORDER  = {'Entry': 1, 'Mid': 2, 'Senior': 3, 'Lead': 4}

@app.route('/')
def index():
    return render_template('index.html',
                           countries=COUNTRIES,
                           job_roles=JOB_ROLES,
                           exp_levels=EXP_LEVELS)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data     = request.get_json()
        country  = data['country']
        job_role = data['job_role']
        exp_level= data['exp_level']
        exp_years= int(data['exp_years'])

        row = {col: 0 for col in columns}
        row['experience_level'] = EXP_ORDER[exp_level]
        row['experience_years'] = exp_years
        if f'country_{country}' in row:
            row[f'country_{country}'] = 1
        if f'job_role_{job_role}' in row:
            row[f'job_role_{job_role}'] = 1

        X      = pd.DataFrame([row])
        salary = model.predict(X)[0]

        level_comparison = {}
        for lvl in EXP_LEVELS:
            r = {col: 0 for col in columns}
            r['experience_level'] = EXP_ORDER[lvl]
            r['experience_years'] = exp_years
            if f'country_{country}' in r:
                r[f'country_{country}'] = 1
            if f'job_role_{job_role}' in r:
                r[f'job_role_{job_role}'] = 1
            level_comparison[lvl] = round(model.predict(pd.DataFrame([r]))[0])

        return jsonify({
            'salary': round(float(salary)),
            'level_comparison': level_comparison,
            'country': country,
            'job_role': job_role,
            'exp_level': exp_level,
            'exp_years': exp_years
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Buka browser: http://localhost:5000")
    app.run(debug=True, port=5000)
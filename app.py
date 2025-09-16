#!/usr/bin/env python3
"""
Flask Application for NAFLD Machine Learning Framework
Non-Invasive Machine Learning Framework for Early Detection and Risk Prediction of NAFLD
"""

import os
import sqlite3
import joblib
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, make_response
from werkzeug.utils import secure_filename
import io
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# Initialize Flask app
app = Flask(__name__)
app.secret_key = os.environ.get('SESSION_SECRET', 'dev-secret-key-change-in-production')
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('static/plots', exist_ok=True)

# Global variables for ML components
ml_models = None
scaler = None
best_model = None
feature_names = None
model_metadata = None

def init_database():
    """Initialize SQLite database for patient data"""
    conn = sqlite3.connect('nafld_patients.db')
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            age INTEGER,
            bmi REAL,
            alcohol_consumption REAL,
            exercise_frequency REAL,
            diet_quality REAL,
            systolic_bp INTEGER,
            diastolic_bp INTEGER,
            alt REAL,
            ast REAL,
            ggt REAL,
            total_cholesterol INTEGER,
            ldl_cholesterol INTEGER,
            hdl_cholesterol INTEGER,
            triglycerides INTEGER,
            fasting_glucose INTEGER,
            hba1c REAL,
            insulin REAL,
            diabetes INTEGER,
            hypertension INTEGER,
            metabolic_syndrome INTEGER,
            predicted_risk INTEGER,
            risk_probability TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    conn.commit()
    conn.close()

def load_ml_models():
    """Load trained ML models and preprocessing components"""
    global ml_models, scaler, best_model, feature_names, model_metadata
    
    try:
        # Check if all required files exist
        required_files = ['models/metadata.pkl', 'models/best_model.pkl', 'models/scaler.pkl']
        missing_files = [f for f in required_files if not os.path.exists(f)]
        
        if missing_files:
            print(f"⚠️ Missing model files: {missing_files}")
            print("Models need to be trained first")
            return False
            
        # Load all components
        model_metadata = joblib.load('models/metadata.pkl')
        feature_names = model_metadata['feature_names']
        best_model = joblib.load('models/best_model.pkl')
        scaler = joblib.load('models/scaler.pkl')
        
        if os.path.exists('models/all_models.pkl'):
            ml_models = joblib.load('models/all_models.pkl')
        
        # Validate loaded objects
        if best_model is None or scaler is None or feature_names is None:
            print("❌ Error: Loaded model components are None")
            return False
            
        print(f"✅ ML models loaded successfully: {model_metadata.get('best_model_name', 'Unknown')}")
        return True
        
    except Exception as e:
        print(f"❌ Error loading ML models: {e}")
        return False

def train_models_if_needed():
    """Train models if they don't exist"""
    if not os.path.exists('models/best_model.pkl'):
        print("🤖 Training ML models...")
        try:
            from ml_pipeline import NAFLDMLPipeline
            pipeline = NAFLDMLPipeline()
            pipeline.run_full_pipeline()
            load_ml_models()
            return True
        except Exception as e:
            print(f"❌ Error training models: {e}")
            return False
    return True

@app.route('/')
def home():
    """Home page with navigation and overview"""
    return render_template('home.html')

@app.route('/upload', methods=['GET', 'POST'])
def upload_data():
    """Upload patient data via CSV or manual input"""
    if request.method == 'POST':
        if 'file' in request.files:
            # Handle CSV upload
            file = request.files['file']
            if file and file.filename.endswith('.csv'):
                try:
                    filename = secure_filename(file.filename)
                    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                    file.save(filepath)
                    
                    # Process CSV
                    df = pd.read_csv(filepath)
                    flash(f'CSV uploaded successfully! {len(df)} patients found.', 'success')
                    return redirect(url_for('predict', source='csv', filename=filename))
                    
                except Exception as e:
                    flash(f'Error processing CSV: {str(e)}', 'error')
        else:
            # Handle manual input
            try:
                patient_data = {
                    'name': request.form.get('name', 'Patient'),
                    'age': int(request.form['age']),
                    'bmi': float(request.form['bmi']),
                    'alcohol_consumption': float(request.form['alcohol_consumption']),
                    'exercise_frequency': float(request.form['exercise_frequency']),
                    'diet_quality': float(request.form['diet_quality']),
                    'systolic_bp': int(request.form['systolic_bp']),
                    'diastolic_bp': int(request.form['diastolic_bp']),
                    'alt': float(request.form['alt']),
                    'ast': float(request.form['ast']),
                    'ggt': float(request.form['ggt']),
                    'total_cholesterol': int(request.form['total_cholesterol']),
                    'ldl_cholesterol': int(request.form['ldl_cholesterol']),
                    'hdl_cholesterol': int(request.form['hdl_cholesterol']),
                    'triglycerides': int(request.form['triglycerides']),
                    'fasting_glucose': int(request.form['fasting_glucose']),
                    'hba1c': float(request.form['hba1c']),
                    'insulin': float(request.form['insulin']),
                    'diabetes': int(request.form.get('diabetes', 0)),
                    'hypertension': int(request.form.get('hypertension', 0)),
                    'metabolic_syndrome': int(request.form.get('metabolic_syndrome', 0))
                }
                
                # Store in session and redirect to prediction
                from flask import session
                session['patient_data'] = patient_data
                return redirect(url_for('predict', source='manual'))
                
            except (ValueError, KeyError) as e:
                flash(f'Error in form data: {str(e)}', 'error')
    
    return render_template('upload.html')

@app.route('/predict')
def predict():
    """Make NAFLD risk predictions"""
    source = request.args.get('source', 'manual')
    
    # Ensure models are trained
    if not train_models_if_needed():
        flash('Error: ML models not available. Please contact administrator.', 'error')
        return redirect(url_for('home'))
    
    if source == 'manual':
        from flask import session
        patient_data = session.get('patient_data')
        if not patient_data:
            flash('No patient data found. Please enter patient information.', 'error')
            return redirect(url_for('upload_data'))
        
        # Make prediction for single patient
        prediction_result = make_single_prediction(patient_data)
        return render_template('predict.html', 
                             prediction=prediction_result, 
                             patient=patient_data,
                             source='manual')
    
    elif source == 'csv':
        filename = request.args.get('filename')
        if not filename:
            flash('No CSV file specified.', 'error')
            return redirect(url_for('upload_data'))
        
        # Process CSV predictions
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        predictions = make_csv_predictions(filepath)
        return render_template('predict.html', 
                             predictions=predictions, 
                             source='csv')

def make_single_prediction(patient_data):
    """Make prediction for a single patient"""
    try:
        # Prepare feature vector
        features = []
        for feature in feature_names:
            key = feature.lower().replace('_', '_')
            if key in patient_data:
                features.append(patient_data[key])
            else:
                features.append(0)  # Default value
        
        X = np.array(features).reshape(1, -1)
        
        # Scale if needed
        if model_metadata.get('model_uses_scaling', False):
            X = scaler.transform(X)
        
        # Make prediction
        prediction = best_model.predict(X)[0]
        probabilities = best_model.predict_proba(X)[0]
        
        # Risk labels
        risk_labels = ['Low Risk', 'Medium Risk', 'High Risk']
        risk_colors = ['success', 'warning', 'danger']
        
        result = {
            'risk_level': prediction,
            'risk_label': risk_labels[prediction],
            'risk_color': risk_colors[prediction],
            'probabilities': {
                'Low Risk': round(probabilities[0] * 100, 1),
                'Medium Risk': round(probabilities[1] * 100, 1), 
                'High Risk': round(probabilities[2] * 100, 1)
            },
            'confidence': round(max(probabilities) * 100, 1)
        }
        
        # Save to database
        save_patient_to_db(patient_data, result)
        
        return result
        
    except Exception as e:
        print(f"Error making prediction: {e}")
        return {'error': str(e)}

def make_csv_predictions(filepath):
    """Make predictions for CSV data"""
    try:
        df = pd.read_csv(filepath)
        predictions = []
        
        for idx, row in df.iterrows():
            patient_data = row.to_dict()
            result = make_single_prediction(patient_data)
            predictions.append({
                'patient_id': idx + 1,
                'data': patient_data,
                'prediction': result
            })
        
        return predictions
        
    except Exception as e:
        print(f"Error processing CSV: {e}")
        return []

def save_patient_to_db(patient_data, prediction):
    """Save patient data and prediction to database"""
    try:
        conn = sqlite3.connect('nafld_patients.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO patients (
                name, age, bmi, alcohol_consumption, exercise_frequency, diet_quality,
                systolic_bp, diastolic_bp, alt, ast, ggt, total_cholesterol,
                ldl_cholesterol, hdl_cholesterol, triglycerides, fasting_glucose,
                hba1c, insulin, diabetes, hypertension, metabolic_syndrome,
                predicted_risk, risk_probability
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            patient_data.get('name', 'Unknown'),
            patient_data.get('age', 0),
            patient_data.get('bmi', 0),
            patient_data.get('alcohol_consumption', 0),
            patient_data.get('exercise_frequency', 0),
            patient_data.get('diet_quality', 0),
            patient_data.get('systolic_bp', 0),
            patient_data.get('diastolic_bp', 0),
            patient_data.get('alt', 0),
            patient_data.get('ast', 0),
            patient_data.get('ggt', 0),
            patient_data.get('total_cholesterol', 0),
            patient_data.get('ldl_cholesterol', 0),
            patient_data.get('hdl_cholesterol', 0),
            patient_data.get('triglycerides', 0),
            patient_data.get('fasting_glucose', 0),
            patient_data.get('hba1c', 0),
            patient_data.get('insulin', 0),
            patient_data.get('diabetes', 0),
            patient_data.get('hypertension', 0),
            patient_data.get('metabolic_syndrome', 0),
            prediction.get('risk_level', 0),
            str(prediction.get('probabilities', {}))
        ))
        
        conn.commit()
        conn.close()
        
    except Exception as e:
        print(f"Error saving to database: {e}")

@app.route('/dashboard')
def dashboard():
    """Dashboard with model comparison and patient statistics"""
    
    # Load model comparison data
    model_comparison = None
    if os.path.exists('models/model_comparison.csv'):
        model_comparison = pd.read_csv('models/model_comparison.csv')
    
    # Get patient statistics from database
    conn = sqlite3.connect('nafld_patients.db')
    patient_stats = pd.read_sql_query('SELECT * FROM patients', conn)
    conn.close()
    
    # Prepare statistics
    stats = {
        'total_patients': len(patient_stats) if len(patient_stats) > 0 else 0,
        'risk_distribution': {},
        'recent_predictions': []
    }
    
    if len(patient_stats) > 0:
        risk_counts = patient_stats['predicted_risk'].value_counts()
        risk_labels = ['Low Risk', 'Medium Risk', 'High Risk']
        for i in range(3):
            count = risk_counts.get(i, 0)
            percentage = (count / len(patient_stats)) * 100 if len(patient_stats) > 0 else 0
            stats['risk_distribution'][risk_labels[i]] = {
                'count': count,
                'percentage': round(percentage, 1)
            }
        
        # Recent predictions
        recent = patient_stats.tail(5)
        stats['recent_predictions'] = recent.to_dict('records')
    
    return render_template('dashboard.html', 
                         model_comparison=model_comparison,
                         stats=stats)

@app.route('/explain')
def explain():
    """SHAP explanations page"""
    # This would integrate SHAP explanations
    # For now, show basic explanation interface
    return render_template('explain.html')

@app.route('/comparison')
def comparison():
    """Patient comparison page"""
    # Load patients from database for comparison
    conn = sqlite3.connect('nafld_patients.db')
    patients = pd.read_sql_query('SELECT * FROM patients ORDER BY created_at DESC LIMIT 20', conn)
    conn.close()
    
    return render_template('comparison.html', patients=patients.to_dict('records'))

@app.errorhandler(404)
def not_found(error):
    return render_template('error.html', error="Page not found"), 404

@app.errorhandler(500)
def server_error(error):
    return render_template('error.html', error="Internal server error"), 500

if __name__ == '__main__':
    print("🚀 Starting NAFLD ML Web Application...")
    
    # Initialize database
    init_database()
    print("✅ Database initialized")
    
    # Load ML models
    load_ml_models()
    
    print("🌐 Starting Flask server on http://0.0.0.0:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)
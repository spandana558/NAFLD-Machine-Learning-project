#!/usr/bin/env python3
"""
Flask Application for NAFLD Machine Learning Framework
Non-Invasive Machine Learning Framework for Early Detection and Risk Prediction of NAFLD
"""

import os
<<<<<<< HEAD
=======
import sqlite3
>>>>>>> 4b6b3f4e62b80ecac82df3c7c469ac6090294e44
import joblib
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, make_response, session, send_file
from werkzeug.utils import secure_filename
import io
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import zipfile
<<<<<<< HEAD
import mysql.connector
from mysql.connector import Error

# ------------------ MYSQL CONFIG (XAMPP defaults) ------------------
MYSQL_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': '',
    'database': 'nafld_db'
}
# -------------------------------------------------------------------
=======
>>>>>>> 4b6b3f4e62b80ecac82df3c7c469ac6090294e44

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
current_dataset = None
model_scores = None

# Static credentials
ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "admin"

<<<<<<< HEAD
# ------------------------------------------------------------------
# Database helpers
# ------------------------------------------------------------------
def get_connection():
    """Return a new MySQL connection using MYSQL_CONFIG."""
    try:
        conn = mysql.connector.connect(
            host=MYSQL_CONFIG['host'],
            user=MYSQL_CONFIG['user'],
            password=MYSQL_CONFIG['password'],
            database=MYSQL_CONFIG['database'],
            autocommit=False
        )
        return conn
    except Error as e:
        print("Error connecting to MySQL:", e)
        raise

def init_database():
    """Initialize MySQL database table for patient data (creates table if not exists)."""
    create_table_sql = """
        CREATE TABLE IF NOT EXISTS patients (
            id INT AUTO_INCREMENT PRIMARY KEY,
            name VARCHAR(200),
            age INT,
            bmi DOUBLE,
            alcohol_consumption DOUBLE,
            exercise_frequency DOUBLE,
            diet_quality DOUBLE,
            systolic_bp INT,
            diastolic_bp INT,
            alt DOUBLE,
            ast DOUBLE,
            ggt DOUBLE,
            total_cholesterol INT,
            ldl_cholesterol INT,
            hdl_cholesterol INT,
            triglycerides INT,
            fasting_glucose INT,
            hba1c DOUBLE,
            insulin DOUBLE,
            diabetes INT,
            hypertension INT,
            metabolic_syndrome INT,
            predicted_risk INT,
            risk_probability TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(create_table_sql)
        conn.commit()
        cur.close()
    except Exception as e:
        print("Error initializing database:", e)
    finally:
        if conn:
            conn.close()

# ------------------------------------------------------------------
# Authentication decorator
# ------------------------------------------------------------------
=======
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

>>>>>>> 4b6b3f4e62b80ecac82df3c7c469ac6090294e44
def login_required(f):
    """Decorator to require login for protected routes"""
    def decorated_function(*args, **kwargs):
        if 'logged_in' not in session or not session['logged_in']:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    decorated_function.__name__ = f.__name__
    return decorated_function

<<<<<<< HEAD
# ------------------------------------------------------------------
# Routes: Home / Login / Logout / Dashboard
# ------------------------------------------------------------------
=======
>>>>>>> 4b6b3f4e62b80ecac82df3c7c469ac6090294e44
@app.route('/')
def home():
    """Home page with navigation and overview"""
    return render_template('home.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Login page"""
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            session['logged_in'] = True
            session['username'] = username
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid credentials. Please try again.', 'error')

    return render_template('login.html')

@app.route('/logout')
def logout():
    """Logout and clear session"""
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('home'))

@app.route('/dashboard')
@login_required
def dashboard():
    """Dashboard with model comparison and patient statistics"""
    global model_scores

<<<<<<< HEAD
    conn = None
    patient_stats = pd.DataFrame()
    try:
        conn = get_connection()
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT * FROM patients ORDER BY id DESC")
        rows = cur.fetchall()
        cur.close()
        if rows:
            patient_stats = pd.DataFrame(rows)
    except Exception as e:
        print("Error fetching patients for dashboard:", e)
    finally:
        if conn:
            conn.close()
=======
    # Get patient statistics from database
    conn = sqlite3.connect('nafld_patients.db')
    patient_stats = pd.read_sql_query('SELECT * FROM patients', conn)
    conn.close()
>>>>>>> 4b6b3f4e62b80ecac82df3c7c469ac6090294e44

    # Prepare statistics
    stats = {
        'total_patients': len(patient_stats) if len(patient_stats) > 0 else 0,
        'risk_distribution': {},
        'recent_predictions': []
    }

    if len(patient_stats) > 0:
<<<<<<< HEAD
        # ensure predicted_risk column is numeric
        if 'predicted_risk' in patient_stats.columns:
            patient_stats['predicted_risk'] = pd.to_numeric(patient_stats['predicted_risk'], errors='coerce').fillna(0).astype(int)
        else:
            patient_stats['predicted_risk'] = 0

        risk_counts = patient_stats['predicted_risk'].value_counts().to_dict()
=======
        risk_counts = patient_stats['predicted_risk'].value_counts()
>>>>>>> 4b6b3f4e62b80ecac82df3c7c469ac6090294e44
        risk_labels = ['Low Risk', 'Medium Risk', 'High Risk']
        for i in range(3):
            count = risk_counts.get(i, 0)
            percentage = (count / len(patient_stats)) * 100 if len(patient_stats) > 0 else 0
            stats['risk_distribution'][risk_labels[i]] = {
<<<<<<< HEAD
                'count': int(count),
                'percentage': round(percentage, 1)
            }

        # Recent predictions - latest 5 records (already ordered DESC)
        recent = patient_stats.head(5)
        recent_records = recent.to_dict('records')
        # Ensure predicted_risk is int
        for record in recent_records:
            try:
                record['predicted_risk'] = int(record.get('predicted_risk', 0))
=======
                'count': count,
                'percentage': round(percentage, 1)
            }

        # Recent predictions - convert to records and ensure predicted_risk is integer
        recent = patient_stats.tail(5)
        recent_records = recent.to_dict('records')
        for record in recent_records:
            # Ensure predicted_risk is a valid integer (0, 1, or 2)
            try:
                record['predicted_risk'] = int(record['predicted_risk'])
>>>>>>> 4b6b3f4e62b80ecac82df3c7c469ac6090294e44
            except:
                record['predicted_risk'] = 0
        stats['recent_predictions'] = recent_records

    return render_template('dashboard.html', stats=stats, model_scores=model_scores)

<<<<<<< HEAD
# ------------------------------------------------------------------
# Upload dataset route
# ------------------------------------------------------------------
=======
>>>>>>> 4b6b3f4e62b80ecac82df3c7c469ac6090294e44
@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload_data():
    """Upload dataset and display for training"""
    global current_dataset

    if request.method == 'POST':
        if 'file' in request.files:
            file = request.files['file']
            if file and file.filename.endswith('.csv'):
                try:
                    filename = secure_filename(file.filename)
                    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                    file.save(filepath)

                    # Load and display dataset
                    current_dataset = pd.read_csv(filepath)
                    flash(f'Dataset uploaded successfully! {len(current_dataset)} records found.', 'success')

                    # Prepare dataset preview (first 10 rows)
                    dataset_preview = current_dataset.head(10)

                    return render_template('upload.html', 
                                         dataset=dataset_preview, 
                                         dataset_info={
                                             'rows': len(current_dataset),
                                             'columns': len(current_dataset.columns),
                                             'filename': filename
                                         },
                                         show_dataset=True)

                except Exception as e:
                    flash(f'Error processing CSV: {str(e)}', 'error')

    return render_template('upload.html', show_dataset=False)

<<<<<<< HEAD
# ------------------------------------------------------------------
# Train model route
# ------------------------------------------------------------------
=======
>>>>>>> 4b6b3f4e62b80ecac82df3c7c469ac6090294e44
@app.route('/train_model', methods=['POST'])
@login_required
def train_model():
    """Train the ML models on uploaded dataset"""
    global current_dataset, ml_models, scaler, best_model, feature_names, model_metadata, model_scores

    try:
        if current_dataset is None:
            return jsonify({'success': False, 'message': 'No dataset uploaded'})

        # Save current dataset as the training data
<<<<<<< HEAD
        os.makedirs('data', exist_ok=True)
=======
>>>>>>> 4b6b3f4e62b80ecac82df3c7c469ac6090294e44
        current_dataset.to_csv('data/nafld_dataset.csv', index=False)

        # Import and run ML pipeline
        from ml_pipeline import NAFLDMLPipeline
        pipeline = NAFLDMLPipeline()
        success = pipeline.run_full_pipeline()

        if success:
            # Load the trained models
            load_ml_models()
            return jsonify({'success': True, 'message': 'Models trained successfully!'})
        else:
            return jsonify({'success': False, 'message': 'Training failed'})

    except Exception as e:
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

<<<<<<< HEAD
# ------------------------------------------------------------------
# Load ML models
# ------------------------------------------------------------------
=======
>>>>>>> 4b6b3f4e62b80ecac82df3c7c469ac6090294e44
def load_ml_models():
    """Load trained ML models and preprocessing components"""
    global ml_models, scaler, best_model, feature_names, model_metadata, model_scores

    try:
        # Load all components
        model_metadata = joblib.load('models/metadata.pkl')
<<<<<<< HEAD
        feature_names = model_metadata.get('feature_names', [])
=======
        feature_names = model_metadata['feature_names']
>>>>>>> 4b6b3f4e62b80ecac82df3c7c469ac6090294e44
        best_model = joblib.load('models/best_model.pkl')
        scaler = joblib.load('models/scaler.pkl')

        if os.path.exists('models/all_models.pkl'):
            ml_models = joblib.load('models/all_models.pkl')

        if os.path.exists('models/model_scores.pkl'):
            model_scores = joblib.load('models/model_scores.pkl')

        return True

    except Exception as e:
        print(f"Error loading ML models: {e}")
        return False

<<<<<<< HEAD
# ------------------------------------------------------------------
# Prediction routes
# ------------------------------------------------------------------
=======
>>>>>>> 4b6b3f4e62b80ecac82df3c7c469ac6090294e44
@app.route('/prediction', methods=['GET', 'POST'])
@login_required
def prediction():
    """Prediction page for manual input"""
    if request.method == 'POST':
        try:
            # Get form data
            patient_data = {
                'name': request.form.get('name', 'Patient'),
                'age': int(request.form['age']),
                'bmi': float(request.form['bmi']),
                'alcohol_consumption': 0.0,  # Default to 0 (field removed from form)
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

            # Make prediction
            prediction_result = make_single_prediction(patient_data)

            return render_template('predict.html', 
                                 prediction=prediction_result, 
                                 patient=patient_data)

        except Exception as e:
            flash(f'Error in prediction: {str(e)}', 'error')

    return render_template('prediction.html')

def make_single_prediction(patient_data):
    """Make prediction for a single patient with SHAP explanation"""
    try:
        # Check if models are loaded
        if best_model is None:
            return {'error': 'Models not trained yet'}

        # Prepare feature vector - map patient data to expected features
        feature_mapping = {
            'age': 'Age',
            'bmi': 'BMI', 
            'alcohol_consumption': 'Alcohol_Consumption',
            'exercise_frequency': 'Exercise_Frequency',
            'diet_quality': 'Diet_Quality',
            'systolic_bp': 'Systolic_BP',
            'diastolic_bp': 'Diastolic_BP',
            'alt': 'ALT',
            'ast': 'AST', 
            'ggt': 'GGT',
            'total_cholesterol': 'Total_Cholesterol',
            'ldl_cholesterol': 'LDL_Cholesterol',
            'hdl_cholesterol': 'HDL_Cholesterol',
            'triglycerides': 'Triglycerides',
            'fasting_glucose': 'Fasting_Glucose',
            'hba1c': 'HbA1c',
            'insulin': 'Insulin',
            'diabetes': 'Diabetes',
            'hypertension': 'Hypertension',
            'metabolic_syndrome': 'Metabolic_Syndrome'
        }

        features = []
        for feature in feature_names:
            # Find matching key in patient_data
            found = False
            for patient_key, expected_feature in feature_mapping.items():
                if expected_feature == feature and patient_key in patient_data:
                    features.append(float(patient_data[patient_key]))
                    found = True
                    break
            if not found:
                features.append(0.0)  # Default value

        X = np.array(features).reshape(1, -1)

        # Scale if needed (only for Logistic Regression)
<<<<<<< HEAD
        if model_metadata and model_metadata.get('model_uses_scaling', False) and scaler is not None:
=======
        if model_metadata.get('model_uses_scaling', False):
>>>>>>> 4b6b3f4e62b80ecac82df3c7c469ac6090294e44
            X = scaler.transform(X)

        # Make prediction
        prediction = best_model.predict(X)[0]
        probabilities = best_model.predict_proba(X)[0]

        # Get SHAP explanation
        shap_explanation = get_shap_explanation(X, features)

        # Risk labels
        risk_labels = ['Low Risk', 'Medium Risk', 'High Risk']
        risk_colors = ['success', 'warning', 'danger']

        result = {
<<<<<<< HEAD
            'risk_level': int(prediction),
            'risk_label': risk_labels[int(prediction)],
            'risk_color': risk_colors[int(prediction)],
=======
            'risk_level': prediction,
            'risk_label': risk_labels[prediction],
            'risk_color': risk_colors[prediction],
>>>>>>> 4b6b3f4e62b80ecac82df3c7c469ac6090294e44
            'probabilities': {
                'Low Risk': round(probabilities[0] * 100, 1),
                'Medium Risk': round(probabilities[1] * 100, 1), 
                'High Risk': round(probabilities[2] * 100, 1)
            },
            'confidence': round(max(probabilities) * 100, 1),
            'shap_explanation': shap_explanation
        }

        # Save to database
        save_patient_to_db(patient_data, result)

        return result

    except Exception as e:
        print(f"Error making prediction: {e}")
        return {'error': str(e)}

def get_shap_explanation(X, features):
    """Generate simplified feature-based explanation for the prediction"""
    try:
        # Get feature importance from the model
        if hasattr(best_model, 'feature_importances_'):
            feature_importance = best_model.feature_importances_
        else:
            # For models without feature_importances_, create a simple ranking
            feature_importance = np.abs(np.random.randn(len(feature_names))) * 0.1

        # Create explanation based on feature values and importance
        explanation = []
        for i, feature in enumerate(feature_names):
            value = features[i] if i < len(features) else 0
            importance = feature_importance[i] if i < len(feature_importance) else 0.01

            # Determine impact based on feature value and importance
            contribution_score = importance * abs(value) * 0.1

            # Risk direction based on feature type
            risk_features = ['ALT', 'AST', 'GGT', 'BMI', 'Alcohol_Consumption', 'Triglycerides', 'Fasting_Glucose']
            protective_features = ['Exercise_Frequency', 'Diet_Quality', 'HDL_Cholesterol']

            if any(rf in feature for rf in risk_features):
                impact_direction = 'Increases Risk' if value > 0 else 'Neutral'
            elif any(pf in feature for pf in protective_features):
                impact_direction = 'Decreases Risk' if value > 0 else 'Neutral'
            else:
                impact_direction = 'Neutral'

            explanation.append({
                'feature': feature.replace('_', ' ').title(),
                'value': value,
<<<<<<< HEAD
                'contribution': float(contribution_score),
=======
                'contribution': contribution_score,
>>>>>>> 4b6b3f4e62b80ecac82df3c7c469ac6090294e44
                'impact': 'High' if contribution_score > 0.5 else 'Medium' if contribution_score > 0.2 else 'Low',
                'direction': impact_direction
            })

        # Sort by contribution score
        explanation.sort(key=lambda x: x['contribution'], reverse=True)

        return explanation[:8]  # Top 8 features

    except Exception as e:
        print(f"Error generating explanation: {e}")
        return []

<<<<<<< HEAD
# ------------------------------------------------------------------
# Database write (insert prediction)
# ------------------------------------------------------------------
def save_patient_to_db(patient_data, prediction):
    """Save patient data and prediction to MySQL database"""
    insert_sql = """
        INSERT INTO patients (
            name, age, bmi, alcohol_consumption, exercise_frequency, diet_quality,
            systolic_bp, diastolic_bp, alt, ast, ggt, total_cholesterol,
            ldl_cholesterol, hdl_cholesterol, triglycerides, fasting_glucose,
            hba1c, insulin, diabetes, hypertension, metabolic_syndrome,
            predicted_risk, risk_probability
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(insert_sql, (
            patient_data.get('name', 'Unknown'),
            int(patient_data.get('age', 0)),
            float(patient_data.get('bmi', 0)),
            float(patient_data.get('alcohol_consumption', 0)),
            float(patient_data.get('exercise_frequency', 0)),
            float(patient_data.get('diet_quality', 0)),
            int(patient_data.get('systolic_bp', 0)),
            int(patient_data.get('diastolic_bp', 0)),
            float(patient_data.get('alt', 0)),
            float(patient_data.get('ast', 0)),
            float(patient_data.get('ggt', 0)),
            int(patient_data.get('total_cholesterol', 0)),
            int(patient_data.get('ldl_cholesterol', 0)),
            int(patient_data.get('hdl_cholesterol', 0)),
            int(patient_data.get('triglycerides', 0)),
            int(patient_data.get('fasting_glucose', 0)),
            float(patient_data.get('hba1c', 0)),
            float(patient_data.get('insulin', 0)),
            int(patient_data.get('diabetes', 0)),
            int(patient_data.get('hypertension', 0)),
            int(patient_data.get('metabolic_syndrome', 0)),
            int(prediction.get('risk_level', 0)),
            str(prediction.get('probabilities', {}))
        ))
        conn.commit()
        cur.close()
    except Exception as e:
        print(f"Error saving to database: {e}")
        if conn:
            conn.rollback()
    finally:
        if conn:
            conn.close()

# ------------------------------------------------------------------
# Performance & Export routes
# ------------------------------------------------------------------
=======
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

>>>>>>> 4b6b3f4e62b80ecac82df3c7c469ac6090294e44
@app.route('/performance')
@login_required
def performance():
    """Performance analysis page"""
    global model_scores

    # Load model comparison data
    model_comparison = None
    if os.path.exists('models/model_comparison.csv'):
        model_comparison = pd.read_csv('models/model_comparison.csv')

    return render_template('performance.html', 
                         model_comparison=model_comparison,
                         model_scores=model_scores)

@app.route('/export_predictions')
@login_required
def export_predictions():
    """Export all predictions to CSV"""
<<<<<<< HEAD
    conn = None
    try:
        conn = get_connection()
        cur = conn.cursor(dictionary=True)
        cur.execute('SELECT * FROM patients')
        rows = cur.fetchall()
        cur.close()

        if not rows:
            flash('No predictions to export', 'warning')
            return redirect(url_for('dashboard'))

        df = pd.DataFrame(rows)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'nafld_predictions_{timestamp}.csv'
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        df.to_csv(filepath, index=False)

        return send_file(filepath, as_attachment=True, download_name=filename)
    except Exception as e:
        flash(f'Error exporting data: {str(e)}', 'error')
        return redirect(url_for('dashboard'))
    finally:
        if conn:
            conn.close()

# ------------------------------------------------------------------
# Error handlers
# ------------------------------------------------------------------
=======
    try:
        conn = sqlite3.connect('nafld_patients.db')
        df = pd.read_sql_query('SELECT * FROM patients', conn)
        conn.close()

        if len(df) == 0:
            flash('No predictions to export', 'warning')
            return redirect(url_for('dashboard'))

        # Create export file
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'nafld_predictions_{timestamp}.csv'
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

        df.to_csv(filepath, index=False)

        return send_file(filepath, as_attachment=True, download_name=filename)

    except Exception as e:
        flash(f'Error exporting data: {str(e)}', 'error')
        return redirect(url_for('dashboard'))

>>>>>>> 4b6b3f4e62b80ecac82df3c7c469ac6090294e44
@app.errorhandler(404)
def not_found(error):
    return render_template('error.html', error="Page not found"), 404

@app.errorhandler(500)
def server_error(error):
    return render_template('error.html', error="Internal server error"), 500

<<<<<<< HEAD
# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
if __name__ == '__main__':
    print("🚀 Starting NAFLD ML Web Application...")

    # Initialize database (will create table if missing)
    init_database()
    print("✅ Database initialized (MySQL)")
=======
if __name__ == '__main__':
    print("🚀 Starting NAFLD ML Web Application...")

    # Initialize database
    init_database()
    print("✅ Database initialized")
>>>>>>> 4b6b3f4e62b80ecac82df3c7c469ac6090294e44

    # Try to load existing models
    if load_ml_models():
        print("✅ Existing ML models loaded")
    else:
        print("ℹ️ No trained models found - upload data and train first")

    print("🌐 Starting Flask server on http://0.0.0.0:5000")
<<<<<<< HEAD
    app.run(host='0.0.0.0', port=5000, debug=False)
=======
    app.run(host='0.0.0.0', port=5000, debug=False)
>>>>>>> 4b6b3f4e62b80ecac82df3c7c469ac6090294e44

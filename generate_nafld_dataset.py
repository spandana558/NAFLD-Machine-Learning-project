#!/usr/bin/env python3
"""
Generate comprehensive sample NAFLD dataset with biochemical and lifestyle features
for machine learning model training and testing.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os

def generate_nafld_dataset(n_samples=5000, random_state=42):
    """
    Generate synthetic NAFLD dataset with realistic biochemical and lifestyle features.
    
    Features include:
    - Biochemical markers: ALT, AST, GGT, cholesterol, triglycerides, glucose
    - Lifestyle factors: BMI, age, alcohol consumption, exercise frequency, diet quality
    - Clinical features: blood pressure, diabetes status, metabolic syndrome markers
    
    Target: NAFLD risk level (0=Low, 1=Medium, 2=High)
    """
    
    np.random.seed(random_state)
    
    # Generate age with realistic distribution (25-75 years)
    age = np.random.gamma(2, 20, n_samples) + 25
    age = np.clip(age, 25, 75)
    
    # Generate BMI with realistic distribution 
    bmi = np.random.gamma(4, 6, n_samples) + 18
    bmi = np.clip(bmi, 18, 45)
    
    # Alcohol consumption (units per week, 0-50)
    alcohol_consumption = np.random.exponential(3, n_samples)
    alcohol_consumption = np.clip(alcohol_consumption, 0, 50)
    
    # Exercise frequency (hours per week, 0-20)
    exercise_frequency = np.random.gamma(2, 2, n_samples)
    exercise_frequency = np.clip(exercise_frequency, 0, 20)
    
    # Diet quality score (1-10, higher is better)
    diet_quality = np.random.beta(2, 2, n_samples) * 9 + 1
    
    # Systolic and diastolic blood pressure
    systolic_bp = np.random.normal(130, 20, n_samples)
    systolic_bp = np.clip(systolic_bp, 90, 200)
    
    diastolic_bp = np.random.normal(85, 15, n_samples)
    diastolic_bp = np.clip(diastolic_bp, 60, 120)
    
    # Biochemical markers - these will be influenced by BMI and lifestyle factors
    
    # ALT (Alanine aminotransferase) - liver enzyme, U/L
    alt_base = 20 + (bmi - 25) * 1.5 + alcohol_consumption * 0.8 - exercise_frequency * 0.5
    alt = np.random.normal(alt_base, 8)
    alt = np.clip(alt, 10, 150)
    
    # AST (Aspartate aminotransferase) - liver enzyme, U/L  
    ast_base = 25 + (bmi - 25) * 1.2 + alcohol_consumption * 0.6 - exercise_frequency * 0.3
    ast = np.random.normal(ast_base, 7)
    ast = np.clip(ast, 15, 120)
    
    # GGT (Gamma-glutamyl transferase) - liver enzyme, U/L
    ggt_base = 30 + (bmi - 25) * 2 + alcohol_consumption * 1.5 - diet_quality * 2
    ggt = np.random.normal(ggt_base, 15)
    ggt = np.clip(ggt, 10, 200)
    
    # Total cholesterol (mg/dL)
    cholesterol_base = 180 + (bmi - 25) * 3 + age * 0.5 - exercise_frequency * 2
    total_cholesterol = np.random.normal(cholesterol_base, 30)
    total_cholesterol = np.clip(total_cholesterol, 120, 350)
    
    # LDL cholesterol (mg/dL)
    ldl_cholesterol = total_cholesterol * 0.65 + np.random.normal(0, 15, n_samples)
    ldl_cholesterol = np.clip(ldl_cholesterol, 60, 250)
    
    # HDL cholesterol (mg/dL) - higher is better
    hdl_base = 50 + exercise_frequency * 2 - (bmi - 25) * 0.8 + (10 - diet_quality) * (-2)
    hdl_cholesterol = np.random.normal(hdl_base, 12)
    hdl_cholesterol = np.clip(hdl_cholesterol, 25, 100)
    
    # Triglycerides (mg/dL)
    triglycerides_base = 120 + (bmi - 25) * 8 + alcohol_consumption * 3 - exercise_frequency * 4
    triglycerides = np.random.normal(triglycerides_base, 40)
    triglycerides = np.clip(triglycerides, 50, 500)
    
    # Fasting glucose (mg/dL)
    glucose_base = 85 + (bmi - 25) * 1.5 + age * 0.3 - exercise_frequency * 1.5
    fasting_glucose = np.random.normal(glucose_base, 15)
    fasting_glucose = np.clip(fasting_glucose, 70, 200)
    
    # HbA1c (%)
    hba1c = 5.0 + (fasting_glucose - 90) * 0.02 + np.random.normal(0, 0.3, n_samples)
    hba1c = np.clip(hba1c, 4.0, 12.0)
    
    # Insulin level (μU/mL)
    insulin_base = 8 + (bmi - 25) * 1.2 + (fasting_glucose - 90) * 0.3
    insulin = np.random.normal(insulin_base, 4)
    insulin = np.clip(insulin, 2, 40)
    
    # Binary features
    diabetes = (fasting_glucose > 126) | (hba1c > 6.5)
    hypertension = (systolic_bp > 140) | (diastolic_bp > 90)
    metabolic_syndrome = ((bmi > 30) & (triglycerides > 150) & (hdl_cholesterol < 40)) | \
                         ((fasting_glucose > 100) & (systolic_bp > 130))
    
    # Calculate NAFLD risk based on multiple factors
    risk_score = (
        (bmi - 25) * 0.15 +  # Weight factor
        (alt - 30) * 0.1 +   # Liver enzyme factor  
        (ast - 30) * 0.08 +  # Liver enzyme factor
        (ggt - 40) * 0.05 +  # Liver enzyme factor
        alcohol_consumption * 0.12 +  # Alcohol factor
        (10 - diet_quality) * 0.2 +   # Diet factor (inverted)
        -exercise_frequency * 0.15 +   # Exercise factor (protective)
        diabetes.astype(int) * 2 +      # Diabetes factor
        metabolic_syndrome.astype(int) * 1.5 +  # MetS factor
        (triglycerides - 150) * 0.01 +  # Lipid factor
        (age - 40) * 0.05               # Age factor
    )
    
    # Convert risk score to categorical risk levels
    risk_percentiles = np.percentile(risk_score, [33, 66])
    nafld_risk = np.where(risk_score <= risk_percentiles[0], 0,  # Low risk
                 np.where(risk_score <= risk_percentiles[1], 1, 2))  # Medium, High risk
    
    # Create DataFrame
    data = {
        'Age': np.round(age, 0).astype(int),
        'BMI': np.round(bmi, 1),
        'Alcohol_Consumption': np.round(alcohol_consumption, 1),
        'Exercise_Frequency': np.round(exercise_frequency, 1),
        'Diet_Quality': np.round(diet_quality, 1),
        'Systolic_BP': np.round(systolic_bp, 0).astype(int),
        'Diastolic_BP': np.round(diastolic_bp, 0).astype(int),
        'ALT': np.round(alt, 1),
        'AST': np.round(ast, 1),
        'GGT': np.round(ggt, 1),
        'Total_Cholesterol': np.round(total_cholesterol, 0).astype(int),
        'LDL_Cholesterol': np.round(ldl_cholesterol, 0).astype(int),
        'HDL_Cholesterol': np.round(hdl_cholesterol, 0).astype(int),
        'Triglycerides': np.round(triglycerides, 0).astype(int),
        'Fasting_Glucose': np.round(fasting_glucose, 0).astype(int),
        'HbA1c': np.round(hba1c, 1),
        'Insulin': np.round(insulin, 1),
        'Diabetes': diabetes.astype(int),
        'Hypertension': hypertension.astype(int),
        'Metabolic_Syndrome': metabolic_syndrome.astype(int),
        'NAFLD_Risk': nafld_risk
    }
    
    df = pd.DataFrame(data)
    return df

def main():
    """Generate and save NAFLD dataset"""
    print("Generating comprehensive NAFLD dataset...")
    
    # Generate full dataset
    df = generate_nafld_dataset(n_samples=5000)
    
    # Create data directory if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    # Save full dataset
    df.to_csv('data/nafld_dataset.csv', index=False)
    print(f"Full dataset saved: {df.shape[0]} samples, {df.shape[1]} features")
    
    # Create train/test split and save
    X = df.drop('NAFLD_Risk', axis=1)
    y = df['NAFLD_Risk']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Save training set
    train_df = pd.concat([X_train, y_train], axis=1)
    train_df.to_csv('data/nafld_train.csv', index=False)
    
    # Save test set
    test_df = pd.concat([X_test, y_test], axis=1)
    test_df.to_csv('data/nafld_test.csv', index=False)
    
    print(f"Training set: {train_df.shape[0]} samples")
    print(f"Test set: {test_df.shape[0]} samples")
    
    # Print dataset statistics
    print("\n=== Dataset Statistics ===")
    print("\nNAFLD Risk Distribution:")
    risk_counts = df['NAFLD_Risk'].value_counts().sort_index()
    risk_labels = ['Low Risk', 'Medium Risk', 'High Risk']
    for i, (risk_level, count) in enumerate(risk_counts.items()):
        percentage = (count / len(df)) * 100
        print(f"  {risk_labels[i]} (Level {risk_level}): {count} patients ({percentage:.1f}%)")
    
    print(f"\nFeature Summary:")
    print(f"  Biochemical markers: ALT, AST, GGT, cholesterol panels, glucose, insulin")
    print(f"  Lifestyle factors: BMI, alcohol, exercise, diet quality")
    print(f"  Clinical markers: blood pressure, diabetes, hypertension, metabolic syndrome")
    print(f"  Demographics: Age")
    
    print(f"\nFiles created:")
    print(f"  - data/nafld_dataset.csv (full dataset)")
    print(f"  - data/nafld_train.csv (training set)")
    print(f"  - data/nafld_test.csv (test set)")

if __name__ == "__main__":
    main()
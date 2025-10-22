# Overview

This is a comprehensive Non-Alcoholic Fatty Liver Disease (NAFLD) Machine Learning Framework built with Flask. The application provides an end-to-end solution for NAFLD risk prediction using multiple machine learning algorithms, featuring explainable AI through SHAP integration, patient data management, and comprehensive risk analysis dashboards.

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Frontend Architecture
- **Web Framework**: Flask-based web application with Bootstrap 5 UI framework
- **Template Engine**: Jinja2 templating for dynamic content rendering
- **Styling**: Bootstrap CSS with custom styling and Font Awesome icons
- **Visualization**: Matplotlib and Seaborn for generating charts and plots
- **Client-side Interaction**: JavaScript for dynamic patient comparison functionality

## Backend Architecture
- **Core Framework**: Python Flask application with modular structure
- **ML Pipeline**: Dedicated machine learning pipeline (`ml_pipeline.py`) implementing multiple algorithms
- **Data Processing**: pandas and NumPy for data manipulation and preprocessing
- **Model Management**: Global variables for storing trained models, scalers, and metadata
- **File Handling**: Secure file upload system with size restrictions (16MB max)

## Machine Learning Components
- **Multiple Algorithms**: Random Forest, XGBoost, Logistic Regression, SVM, and KNN classifiers
- **Model Selection**: Automated best model selection based on cross-validation scores
- **Feature Engineering**: StandardScaler for data normalization and preprocessing
- **Explainable AI**: SHAP (SHapley Additive exPlanations) integration for model interpretability
- **Risk Stratification**: Three-level risk classification (Low, Medium, High)
- **Performance Metrics**: Comprehensive model evaluation with accuracy, precision, recall, and F1-score

## Data Storage Solutions
- **Primary Database**: SQLite database (`nafld_patients.db`) for patient data storage
- **Schema Design**: Patient table with comprehensive biochemical and lifestyle features
- **File Storage**: Local file system for uploaded CSV files and generated visualizations
- **Model Persistence**: joblib for saving and loading trained ML models

## Key Features
- **Batch Processing**: CSV file upload for multiple patient predictions
- **Manual Entry**: Individual patient data input with form validation
- **Patient Comparison**: Side-by-side comparison of risk profiles between patients
- **Dashboard Analytics**: Statistical overview with risk distribution and patient counts
- **Explainable Predictions**: SHAP values showing feature importance and contribution analysis

## Data Processing Pipeline
- **Data Generation**: Synthetic NAFLD dataset generator with realistic biochemical markers
- **Feature Set**: Age, BMI, alcohol consumption, exercise frequency, diet quality, blood pressure, liver enzymes (ALT, AST, GGT), cholesterol levels
- **Preprocessing**: Data validation, scaling, and feature engineering
- **Model Training**: Cross-validation with hyperparameter optimization for multiple algorithms

# External Dependencies

## Core Python Libraries
- **Flask**: Web application framework and routing
- **pandas**: Data manipulation and CSV processing
- **NumPy**: Numerical computing and array operations
- **scikit-learn**: Machine learning algorithms and preprocessing tools
- **XGBoost**: Gradient boosting algorithm implementation

## Visualization and Analysis
- **matplotlib**: Static plotting and chart generation
- **seaborn**: Statistical data visualization
- **SHAP**: Model explainability and feature importance analysis

## Data Persistence
- **SQLite3**: Embedded database for patient data storage
- **joblib**: Model serialization and persistence

## Frontend Dependencies
- **Bootstrap 5**: CSS framework for responsive UI design
- **Font Awesome 6**: Icon library for enhanced user interface

## File Processing
- **Werkzeug**: Secure filename handling for file uploads
- **io/base64**: Image processing for plot generation and display

## Development Tools
- **warnings**: Error handling and debugging utilities
- Standard Python libraries: os, sqlite3, io, base64 for system operations
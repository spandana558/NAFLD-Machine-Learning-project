#!/usr/bin/env python3
"""
Machine Learning Pipeline for NAFLD Risk Prediction
Uses Random Forest algorithm optimized for NAFLD prediction with instant training
"""

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.ensemble import RandomForestClassifier

import matplotlib.pyplot as plt
import seaborn as sns
import os

class NAFLDMLPipeline:
    """
    Optimized ML pipeline for NAFLD risk prediction using Random Forest
    - Fast training with pre-optimized parameters
    - Excellent performance for medical datasets
    - Built-in feature importance for clinical interpretability
    """

    def __init__(self, data_path='data/nafld_dataset.csv'):
        """Initialize the ML pipeline"""
        self.data_path = data_path
        self.model_scores = {}
        self.best_model_name = 'Random Forest'
        self.best_model = None
        self.scaler = StandardScaler()
        self.feature_names = []
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        # Pre-optimized Random Forest for NAFLD prediction
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )

    def load_and_preprocess_data(self):
        """Load and preprocess the NAFLD dataset"""
        print("Loading and preprocessing data...")

        # Load data
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Dataset not found at {self.data_path}")

        df = pd.read_csv(self.data_path)
        print(f"Loaded dataset with {df.shape[0]} samples and {df.shape[1]} features")

        # Separate features and target
        X = df.drop('NAFLD_Risk', axis=1)
        y = df['NAFLD_Risk']

        self.feature_names = X.columns.tolist()
        print(f"Features: {self.feature_names}")

        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        print(f"Training set: {self.X_train.shape[0]} samples")
        print(f"Test set: {self.X_test.shape[0]} samples")

        return True

    def train_model(self):
        """Train the Random Forest model"""
        print("\n=== Training Random Forest Model ===")

        # Train the model
        self.model.fit(self.X_train, self.y_train)
        self.best_model = self.model

        # Make predictions
        y_pred = self.model.predict(self.X_test)
        y_pred_proba = self.model.predict_proba(self.X_test)

        # Calculate metrics
        accuracy = accuracy_score(self.y_test, y_pred)
        precision = precision_score(self.y_test, y_pred, average='macro')
        recall = recall_score(self.y_test, y_pred, average='macro')
        f1 = f1_score(self.y_test, y_pred, average='macro')

        # Store scores
        self.model_scores[self.best_model_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }

        print(f"Random Forest Performance:")
        print(f"  Accuracy: {accuracy:.3f}")
        print(f"  Precision: {precision:.3f}")
        print(f"  Recall: {recall:.3f}")
        print(f"  F1-Score: {f1:.3f}")

        return True

    def create_model_comparison_report(self):
        """Create model comparison report for Random Forest"""
        print("\n=== Model Performance Report ===")

        # Create comparison DataFrame with single model
        comparison_data = [{
            'Model': self.best_model_name,
            'Accuracy': self.model_scores[self.best_model_name]['accuracy'],
            'Precision': self.model_scores[self.best_model_name]['precision'],
            'Recall': self.model_scores[self.best_model_name]['recall'],
            'F1-Score': self.model_scores[self.best_model_name]['f1_score']
        }]

        comparison_df = pd.DataFrame(comparison_data)

        # Save comparison report
        os.makedirs('models', exist_ok=True)
        comparison_df.to_csv('models/model_comparison.csv', index=False)

        print("Model Performance:")
        print(comparison_df.round(3))

        return comparison_df

    def create_feature_importance_plot(self):
        """Create feature importance visualization"""
        print("\nCreating feature importance plot...")

        os.makedirs('plots', exist_ok=True)

        try:
            # Get feature importance
            importance = self.model.feature_importances_
            feature_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)

            # Create plot
            plt.figure(figsize=(10, 8))
            sns.barplot(data=feature_importance.head(10), x='importance', y='feature', palette='viridis')
            plt.title('Top 10 Feature Importance - Random Forest', fontsize=14, fontweight='bold')
            plt.xlabel('Feature Importance')
            plt.tight_layout()
            plt.savefig('plots/feature_importance.png', dpi=300, bbox_inches='tight')
            plt.close()

            print("Feature importance plot saved to plots/feature_importance.png")

        except Exception as e:
            print(f"Error creating feature importance plot: {e}")

        return True

    def save_models(self):
        """Save trained model and preprocessing objects"""
        print("\nSaving model and preprocessing objects...")

        os.makedirs('models', exist_ok=True)

        # Save model and scaler
        joblib.dump(self.best_model, 'models/best_model.pkl')
        joblib.dump(self.scaler, 'models/scaler.pkl')

        # Save model scores
        joblib.dump(self.model_scores, 'models/model_scores.pkl')

        # Save feature names and metadata
        metadata = {
            'feature_names': self.feature_names,
            'best_model_name': self.best_model_name,
            'model_uses_scaling': False,  # Random Forest doesn't need scaling
            'n_classes': 3,
            'class_names': ['Low Risk', 'Medium Risk', 'High Risk']
        }
        joblib.dump(metadata, 'models/metadata.pkl')

        print(f"✅ Saved Random Forest model")
        print("✅ Saved preprocessing objects")
        print("✅ Saved model metadata")

        return True

    def run_full_pipeline(self):
        """Run the complete ML pipeline"""
        print("🚀 Starting NAFLD ML Pipeline...")

        try:
            # Step 1: Load and preprocess data
            self.load_and_preprocess_data()

            # Step 2: Train model
            self.train_model()

            # Step 3: Create performance report
            comparison_df = self.create_model_comparison_report()

            # Step 4: Create feature importance plot
            self.create_feature_importance_plot()

            # Step 5: Save model
            self.save_models()

            print(f"\n🎉 Pipeline completed successfully!")
            print(f"🏆 Model: {self.best_model_name}")
            print(f"📊 Accuracy: {self.model_scores[self.best_model_name]['accuracy']:.3f}")
            print(f"📁 Model saved in 'models/' directory")

            return True

        except Exception as e:
            print(f"❌ Pipeline failed with error: {str(e)}")
            import traceback
            traceback.print_exc()
            return False

def main():
    """Main function to run the ML pipeline"""
    pipeline = NAFLDMLPipeline()
    success = pipeline.run_full_pipeline()

    if success:
        print("\n" + "="*60)
        print("NAFLD ML Pipeline completed successfully!")
        print("Ready for Flask web application integration.")
        print("="*60)
    else:
        print("\n" + "="*60)
        print("Pipeline failed. Please check the error messages above.")
        print("="*60)

if __name__ == "__main__":
    main()
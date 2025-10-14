
#!/usr/bin/env python3
"""
Machine Learning Pipeline for NAFLD Risk Prediction
Compares Random Forest, Decision Tree, and XGBoost algorithms
"""

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import matplotlib.pyplot as plt
import seaborn as sns
import os

class NAFLDMLPipeline:
    """
    ML pipeline for NAFLD risk prediction comparing three algorithms:
    - Random Forest
    - Decision Tree
    - XGBoost
    """

    def __init__(self, data_path='data/nafld_dataset.csv'):
        """Initialize the ML pipeline"""
        self.data_path = data_path
        self.models = {}
        self.model_scores = {}
        self.confusion_matrices = {}
        self.best_model_name = None
        self.best_model = None
        self.scaler = StandardScaler()
        self.feature_names = []
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

    def load_and_preprocess_data(self):
        """Load and preprocess the NAFLD dataset"""
        print("Loading and preprocessing data...")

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

    def train_models(self):
        """Train all three models"""
        print("\n=== Training Models ===")

        # Define models
        self.models = {
            'Random Forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),
            'Decision Tree': DecisionTreeClassifier(
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=4,
                random_state=42
            ),
            'XGBoost': XGBClassifier(
                n_estimators=200,
                max_depth=10,
                learning_rate=0.1,
                random_state=42,
                eval_metric='mlogloss'
            )
        }

        # Train each model
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            model.fit(self.X_train, self.y_train)
            
            # Make predictions
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred, average='macro')
            recall = recall_score(self.y_test, y_pred, average='macro')
            f1 = f1_score(self.y_test, y_pred, average='macro')
            
            # Calculate confusion matrix
            cm = confusion_matrix(self.y_test, y_pred)
            
            # Store results
            self.model_scores[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            self.confusion_matrices[name] = cm
            
            print(f"{name} Performance:")
            print(f"  Accuracy: {accuracy:.3f}")
            print(f"  Precision: {precision:.3f}")
            print(f"  Recall: {recall:.3f}")
            print(f"  F1-Score: {f1:.3f}")

        # Determine best model
        best_accuracy = 0
        for name, scores in self.model_scores.items():
            if scores['accuracy'] > best_accuracy:
                best_accuracy = scores['accuracy']
                self.best_model_name = name
                self.best_model = self.models[name]

        print(f"\n🏆 Best Model: {self.best_model_name} (Accuracy: {best_accuracy:.3f})")

        return True

    def create_confusion_matrices(self):
        """Create confusion matrix visualizations for all models"""
        print("\nCreating confusion matrices...")
        
        os.makedirs('plots', exist_ok=True)
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        risk_labels = ['Low Risk', 'Medium Risk', 'High Risk']
        
        for idx, (name, cm) in enumerate(self.confusion_matrices.items()):
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=risk_labels, yticklabels=risk_labels,
                       ax=axes[idx], cbar_kws={'label': 'Count'})
            axes[idx].set_title(f'{name}\nAccuracy: {self.model_scores[name]["accuracy"]:.3f}')
            axes[idx].set_ylabel('True Label')
            axes[idx].set_xlabel('Predicted Label')
        
        plt.tight_layout()
        plt.savefig('plots/confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✅ Confusion matrices saved to plots/confusion_matrices.png")

    def create_model_comparison_chart(self):
        """Create model comparison visualization"""
        print("\nCreating model comparison chart...")
        
        os.makedirs('plots', exist_ok=True)
        
        # Prepare data
        models = list(self.model_scores.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(metric_labels))
        width = 0.25
        
        for idx, model in enumerate(models):
            values = [self.model_scores[model][m] for m in metrics]
            offset = width * (idx - 1)
            bars = ax.bar(x + offset, values, width, label=model)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Algorithm Performance Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels)
        ax.legend(loc='lower right')
        ax.set_ylim(0, 1.1)
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('plots/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✅ Model comparison chart saved to plots/model_comparison.png")

    def create_model_comparison_report(self):
        """Create model comparison report"""
        print("\n=== Model Performance Report ===")

        comparison_data = []
        for name in self.models.keys():
            comparison_data.append({
                'Model': name,
                'Accuracy': float(self.model_scores[name]['accuracy']),
                'Precision': float(self.model_scores[name]['precision']),
                'Recall': float(self.model_scores[name]['recall']),
                'F1-Score': float(self.model_scores[name]['f1_score']),
                'Best': '✓' if name == self.best_model_name else ''
            })

        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('Accuracy', ascending=False)

        os.makedirs('models', exist_ok=True)
        comparison_df.to_csv('models/model_comparison.csv', index=False)
        
        print(f"\n✅ Model comparison saved to models/model_comparison.csv")
        print(f"   Contains {len(comparison_df)} models")

        print("\nModel Performance Comparison:")
        print(comparison_df.round(3).to_string(index=False))
        
        print(f"\n🏆 Best Algorithm: {self.best_model_name}")
        print(f"   Accuracy: {self.model_scores[self.best_model_name]['accuracy']:.3f}")

        return comparison_df

    def create_feature_importance_plot(self):
        """Create feature importance visualization for Random Forest"""
        print("\nCreating feature importance plot...")

        os.makedirs('plots', exist_ok=True)

        try:
            rf_model = self.models['Random Forest']
            importance = rf_model.feature_importances_
            feature_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)

            plt.figure(figsize=(10, 8))
            sns.barplot(data=feature_importance.head(10), x='importance', y='feature', palette='viridis')
            plt.title('Top 10 Feature Importance - Random Forest', fontsize=14, fontweight='bold')
            plt.xlabel('Feature Importance')
            plt.tight_layout()
            plt.savefig('plots/feature_importance.png', dpi=300, bbox_inches='tight')
            plt.close()

            print("✅ Feature importance plot saved to plots/feature_importance.png")

        except Exception as e:
            print(f"Error creating feature importance plot: {e}")

        return True

    def save_models(self):
        """Save trained models and preprocessing objects"""
        print("\nSaving models and preprocessing objects...")

        os.makedirs('models', exist_ok=True)

        # Save all models
        joblib.dump(self.models, 'models/all_models.pkl')
        joblib.dump(self.best_model, 'models/best_model.pkl')
        joblib.dump(self.scaler, 'models/scaler.pkl')
        joblib.dump(self.model_scores, 'models/model_scores.pkl')

        # Save metadata
        metadata = {
            'feature_names': self.feature_names,
            'best_model_name': self.best_model_name,
            'model_uses_scaling': False,
            'n_classes': 3,
            'class_names': ['Low Risk', 'Medium Risk', 'High Risk']
        }
        joblib.dump(metadata, 'models/metadata.pkl')

        print(f"✅ Saved all models (Random Forest, Decision Tree, XGBoost)")
        print(f"✅ Best model: {self.best_model_name}")
        print("✅ Saved preprocessing objects and metadata")

        return True

    def run_full_pipeline(self):
        """Run the complete ML pipeline"""
        print("🚀 Starting NAFLD ML Pipeline with 3 Algorithms...")

        try:
            self.load_and_preprocess_data()
            self.train_models()
            self.create_confusion_matrices()
            self.create_model_comparison_chart()
            self.create_model_comparison_report()
            self.create_feature_importance_plot()
            self.save_models()

            print(f"\n🎉 Pipeline completed successfully!")
            print(f"🏆 Best Model: {self.best_model_name}")
            print(f"📊 Accuracy: {self.model_scores[self.best_model_name]['accuracy']:.3f}")
            print(f"📁 Models and visualizations saved")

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

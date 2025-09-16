#!/usr/bin/env python3
"""
Machine Learning Pipeline for NAFLD Risk Prediction
Implements multiple ML algorithms with model comparison and SHAP explanations
"""

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import matplotlib.pyplot as plt
import seaborn as sns
import shap
import os

class NAFLDMLPipeline:
    """
    Comprehensive ML pipeline for NAFLD risk prediction with model comparison and SHAP explanations
    """
    
    def __init__(self, data_path='data/nafld_dataset.csv'):
        """Initialize the ML pipeline"""
        self.data_path = data_path
        self.models = {}
        self.model_scores = {}
        self.best_model_name = None
        self.best_model = None
        self.scaler = StandardScaler()
        self.feature_names = []
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
        # Define models to train with extensive comparison
        self.model_configs = {
            'Random Forest': {
                'model': RandomForestClassifier(random_state=42, n_jobs=1),
                'params': {
                    'n_estimators': [50, 100, 150],
                    'max_depth': [10, 15, None],
                    'min_samples_split': [2, 5]
                }
            },
            'XGBoost': {
                'model': XGBClassifier(random_state=42, eval_metric='mlogloss', n_jobs=1, tree_method='hist'),
                'params': {
                    'n_estimators': [50, 100, 150],
                    'max_depth': [3, 6, 9],
                    'learning_rate': [0.1, 0.2]
                }
            },
            'Logistic Regression': {
                'model': LogisticRegression(random_state=42, max_iter=1000),
                'params': {
                    'C': [0.1, 1, 10, 100],
                    'solver': ['liblinear', 'lbfgs']
                }
            },
            'SVM': {
                'model': SVC(random_state=42, probability=True),
                'params': {
                    'C': [0.1, 1, 10],
                    'kernel': ['rbf', 'linear'],
                    'gamma': ['scale', 'auto']
                }
            },
            'KNN': {
                'model': KNeighborsClassifier(),
                'params': {
                    'n_neighbors': [3, 5, 7, 9],
                    'weights': ['uniform', 'distance'],
                    'metric': ['euclidean', 'manhattan']
                }
            },
            'Decision Tree': {
                'model': DecisionTreeClassifier(random_state=42),
                'params': {
                    'max_depth': [5, 10, 15, None],
                    'min_samples_split': [2, 5, 10],
                    'criterion': ['gini', 'entropy']
                }
            },
            'Gradient Boosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 150],
                    'learning_rate': [0.1, 0.2, 0.3],
                    'max_depth': [3, 5, 7]
                }
            },
            'Extra Trees': {
                'model': ExtraTreesClassifier(random_state=42, n_jobs=1),
                'params': {
                    'n_estimators': [50, 100, 150],
                    'max_depth': [10, 15, None],
                    'min_samples_split': [2, 5]
                }
            }
        }
        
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
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"Training set: {self.X_train.shape[0]} samples")
        print(f"Test set: {self.X_test.shape[0]} samples")
        
        # Print class distribution
        print("\nClass distribution:")
        risk_labels = ['Low Risk', 'Medium Risk', 'High Risk']
        for i in range(3):
            train_count = np.sum(self.y_train == i)
            test_count = np.sum(self.y_test == i)
            print(f"  {risk_labels[i]}: Train={train_count}, Test={test_count}")
            
        return True
        
    def train_models(self):
        """Train and optimize all ML models"""
        print("\n=== Training and Optimizing Models ===")
        
        for name, config in self.model_configs.items():
            print(f"\nTraining {name}...")
            
            # Determine if scaling is needed
            if name in ['Logistic Regression', 'SVM', 'KNN']:
                X_train_model = self.X_train_scaled
                X_test_model = self.X_test_scaled
            else:
                X_train_model = self.X_train
                X_test_model = self.X_test
            
            # Grid search for hyperparameter optimization
            grid_search = GridSearchCV(
                config['model'], 
                config['params'], 
                cv=5, 
                scoring='f1_macro',
                n_jobs=-1,
                verbose=0
            )
            
            grid_search.fit(X_train_model, self.y_train)
            
            # Store best model
            best_model = grid_search.best_estimator_
            self.models[name] = {
                'model': best_model,
                'best_params': grid_search.best_params_,
                'scaled': name in ['Logistic Regression', 'SVM', 'KNN']
            }
            
            # Make predictions
            y_pred = best_model.predict(X_test_model)
            y_pred_proba = best_model.predict_proba(X_test_model)
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred, average='macro')
            recall = recall_score(self.y_test, y_pred, average='macro')
            f1 = f1_score(self.y_test, y_pred, average='macro')
            
            # Store scores
            self.model_scores[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"  Best params: {grid_search.best_params_}")
            print(f"  Accuracy: {accuracy:.3f}")
            print(f"  Precision: {precision:.3f}")
            print(f"  Recall: {recall:.3f}")
            print(f"  F1-Score: {f1:.3f}")
            
        # Select best model based on accuracy (as requested)
        best_accuracy = 0
        best_f1 = 0
        for name, scores in self.model_scores.items():
            # Primary criterion: accuracy, secondary: F1-score
            if (scores['accuracy'] > best_accuracy) or \
               (scores['accuracy'] == best_accuracy and scores['f1_score'] > best_f1):
                best_accuracy = scores['accuracy']
                best_f1 = scores['f1_score']
                self.best_model_name = name
                
        self.best_model = self.models[self.best_model_name]['model']
        print(f"\n🏆 Best Model: {self.best_model_name}")
        print(f"   Accuracy: {best_accuracy:.3f}")
        print(f"   F1-Score: {best_f1:.3f}")
        print(f"   Selected based on highest accuracy")
        
        return True
        
    def create_model_comparison_report(self):
        """Create comprehensive model comparison report"""
        print("\n=== Model Comparison Report ===")
        
        # Create comparison DataFrame
        comparison_data = []
        for name, scores in self.model_scores.items():
            comparison_data.append({
                'Model': name,
                'Accuracy': scores['accuracy'],
                'Precision': scores['precision'],
                'Recall': scores['recall'],
                'F1-Score': scores['f1_score']
            })
            
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('F1-Score', ascending=False)
        
        # Save comparison report
        os.makedirs('models', exist_ok=True)
        comparison_df.to_csv('models/model_comparison.csv', index=False)
        
        print("\nModel Performance Ranking:")
        print(comparison_df.round(3))
        
        # Create visualization
        self._plot_model_comparison(comparison_df)
        
        return comparison_df
        
    def _plot_model_comparison(self, comparison_df):
        """Create model comparison visualizations"""
        
        # Set up the plotting style
        plt.style.use('default')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('NAFLD ML Model Performance Comparison', fontsize=16, fontweight='bold')
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx//2, idx%2]
            bars = ax.bar(comparison_df['Model'], comparison_df[metric], 
                         color=colors[idx], alpha=0.8)
            ax.set_title(f'{metric} Comparison', fontweight='bold')
            ax.set_ylabel(metric)
            ax.set_ylim(0, 1)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
            
            # Rotate x-axis labels
            ax.set_xticklabels(comparison_df['Model'], rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig('models/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Model comparison plot saved to models/model_comparison.png")
        
    def setup_shap_explainer(self):
        """Set up SHAP explainer for the best model"""
        print(f"\nSetting up SHAP explainer for {self.best_model_name}...")
        
        # Use appropriate dataset (scaled or not)
        if self.models[self.best_model_name]['scaled']:
            X_train_model = pd.DataFrame(self.X_train_scaled, columns=self.feature_names)
            X_test_model = pd.DataFrame(self.X_test_scaled, columns=self.feature_names)
        else:
            X_train_model = self.X_train
            X_test_model = self.X_test
        
        # Create appropriate explainer based on model type
        if self.best_model_name in ['Random Forest', 'XGBoost']:
            self.shap_explainer = shap.TreeExplainer(self.best_model)
            self.shap_values = self.shap_explainer.shap_values(X_test_model)
        else:
            # Use KernelExplainer for other models (slower but works for all)
            self.shap_explainer = shap.KernelExplainer(
                self.best_model.predict_proba, 
                shap.sample(X_train_model, 100)
            )
            self.shap_values = self.shap_explainer.shap_values(X_test_model.iloc[:100])
        
        # Store test data for explanations
        self.X_test_shap = X_test_model
        
        print(f"SHAP explainer ready for {self.best_model_name}")
        return True
        
    def create_shap_visualizations(self):
        """Create SHAP visualizations for model interpretability"""
        print("\nCreating SHAP visualizations...")
        
        os.makedirs('plots', exist_ok=True)
        
        # For multiclass, SHAP values is a list of arrays (one per class)
        if isinstance(self.shap_values, list):
            shap_values_for_plot = self.shap_values
        else:
            shap_values_for_plot = self.shap_values
            
        try:
            # Summary plot
            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values_for_plot, self.X_test_shap, 
                            class_names=['Low Risk', 'Medium Risk', 'High Risk'],
                            show=False)
            plt.title(f'SHAP Summary Plot - {self.best_model_name}', fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig('plots/shap_summary.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            # Feature importance plot
            plt.figure(figsize=(10, 8))
            if isinstance(shap_values_for_plot, list):
                # For multiclass, use the High Risk class (index 2)
                shap.summary_plot(shap_values_for_plot[2], self.X_test_shap, 
                                plot_type="bar", show=False)
                plt.title(f'SHAP Feature Importance - High Risk Class - {self.best_model_name}', 
                         fontsize=14, fontweight='bold')
            else:
                shap.summary_plot(shap_values_for_plot, self.X_test_shap, 
                                plot_type="bar", show=False)
                plt.title(f'SHAP Feature Importance - {self.best_model_name}', 
                         fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig('plots/shap_importance.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print("SHAP visualizations saved to plots/ directory")
            
        except Exception as e:
            print(f"Error creating SHAP visualizations: {e}")
            print("SHAP explainer is ready, but visualization creation failed")
            
        return True
        
    def save_models(self):
        """Save all trained models and preprocessing objects"""
        print("\nSaving models and preprocessing objects...")
        
        os.makedirs('models', exist_ok=True)
        
        # Save best model
        joblib.dump(self.best_model, 'models/best_model.pkl')
        joblib.dump(self.scaler, 'models/scaler.pkl')
        
        # Save all models
        joblib.dump(self.models, 'models/all_models.pkl')
        joblib.dump(self.model_scores, 'models/model_scores.pkl')
        
        # Save SHAP explainer if available
        if hasattr(self, 'shap_explainer'):
            joblib.dump(self.shap_explainer, 'models/shap_explainer.pkl')
            
        # Save feature names and other metadata
        metadata = {
            'feature_names': self.feature_names,
            'best_model_name': self.best_model_name,
            'model_uses_scaling': self.models[self.best_model_name]['scaled'],
            'n_classes': 3,
            'class_names': ['Low Risk', 'Medium Risk', 'High Risk']
        }
        joblib.dump(metadata, 'models/metadata.pkl')
        
        print(f"✅ Saved best model: {self.best_model_name}")
        print("✅ Saved preprocessing objects")
        print("✅ Saved model metadata")
        
        return True
        
    def run_full_pipeline(self):
        """Run the complete ML pipeline"""
        print("🚀 Starting NAFLD ML Pipeline...")
        
        try:
            # Step 1: Load and preprocess data
            self.load_and_preprocess_data()
            
            # Step 2: Train all models
            self.train_models()
            
            # Step 3: Create model comparison
            comparison_df = self.create_model_comparison_report()
            
            # Step 4: Set up SHAP explainer
            self.setup_shap_explainer()
            
            # Step 5: Create SHAP visualizations
            self.create_shap_visualizations()
            
            # Step 6: Save all models
            self.save_models()
            
            print(f"\n🎉 Pipeline completed successfully!")
            print(f"🏆 Best Model: {self.best_model_name}")
            print(f"📊 F1-Score: {self.model_scores[self.best_model_name]['f1_score']:.3f}")
            print(f"📁 Models saved in 'models/' directory")
            print(f"📈 Plots saved in 'plots/' directory")
            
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
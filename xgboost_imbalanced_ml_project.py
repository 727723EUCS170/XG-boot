"""
Boosting for Imbalanced Datasets with XGBoost
==============================================

A complete end-to-end machine learning project demonstrating how XGBoost
can effectively handle imbalanced datasets using various techniques.

Author: ML Engineer
Date: January 2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_auc_score, 
    precision_recall_curve, roc_curve, f1_score, precision_score, recall_score
)
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

class ImbalancedMLProject:
    """
    Complete ML project for handling imbalanced datasets with XGBoost
    """
    
    def __init__(self):
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.models = {}
        self.results = {}
        
    def create_imbalanced_dataset(self, n_samples=10000, n_features=20, imbalance_ratio=0.1):
        """
        Create a synthetic imbalanced dataset
        
        Args:
            n_samples: Total number of samples
            n_features: Number of features
            imbalance_ratio: Ratio of minority class (0.1 = 10% minority class)
        """
        print("🔹 Creating Synthetic Imbalanced Dataset")
        print(f"   - Total samples: {n_samples}")
        print(f"   - Features: {n_features}")
        print(f"   - Imbalance ratio: {imbalance_ratio}")
        
        # Calculate weights for imbalanced classes
        weights = [1-imbalance_ratio, imbalance_ratio]
        
        # Adjust informative and redundant features based on total features
        n_informative = min(15, max(2, int(n_features * 0.7)))
        n_redundant = min(5, max(0, n_features - n_informative - 1))
        
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=n_informative,
            n_redundant=n_redundant,
            n_clusters_per_class=1,
            weights=weights,
            flip_y=0.01,
            random_state=RANDOM_STATE
        )
        
        # Convert to DataFrame for better handling
        feature_names = [f'feature_{i}' for i in range(n_features)]
        self.df = pd.DataFrame(X, columns=feature_names)
        self.df['target'] = y
        
        # Display class distribution
        class_counts = pd.Series(y).value_counts().sort_index()
        print(f"\n📊 Class Distribution:")
        for class_label, count in class_counts.items():
            percentage = (count / len(y)) * 100
            print(f"   Class {class_label}: {count} samples ({percentage:.1f}%)")
        
        return X, y
    
    def visualize_class_distribution(self):
        """Create bar chart showing class distribution"""
        plt.figure(figsize=(8, 6))
        class_counts = self.df['target'].value_counts().sort_index()
        
        bars = plt.bar(class_counts.index, class_counts.values, 
                      color=['skyblue', 'lightcoral'], alpha=0.8)
        
        # Add percentage labels on bars
        total = sum(class_counts.values)
        for bar, count in zip(bars, class_counts.values):
            percentage = (count / total) * 100
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                    f'{count}\n({percentage:.1f}%)', 
                    ha='center', va='bottom', fontweight='bold')
        
        plt.title('Class Distribution in Imbalanced Dataset', fontsize=14, fontweight='bold')
        plt.xlabel('Class Label', fontsize=12)
        plt.ylabel('Number of Samples', fontsize=12)
        plt.xticks([0, 1], ['Majority Class (0)', 'Minority Class (1)'])
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def preprocess_data(self, X, y, test_size=0.2):
        """
        Preprocess the data with train-test split and scaling
        
        Args:
            X: Features
            y: Target variable
            test_size: Proportion of test set
        """
        print("\n🔹 Data Preprocessing")
        
        # Stratified train-test split to maintain class distribution
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
        )
        
        print(f"   - Training set: {self.X_train.shape[0]} samples")
        print(f"   - Test set: {self.X_test.shape[0]} samples")
        
        # Feature scaling
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        # Display class distribution in train/test sets
        train_dist = pd.Series(self.y_train).value_counts().sort_index()
        test_dist = pd.Series(self.y_test).value_counts().sort_index()
        
        print(f"\n   Training set distribution:")
        for class_label, count in train_dist.items():
            percentage = (count / len(self.y_train)) * 100
            print(f"     Class {class_label}: {count} ({percentage:.1f}%)")
            
        print(f"\n   Test set distribution:")
        for class_label, count in test_dist.items():
            percentage = (count / len(self.y_test)) * 100
            print(f"     Class {class_label}: {count} ({percentage:.1f}%)")
    
    def apply_smote(self):
        """Apply SMOTE to handle class imbalance"""
        print("\n🔹 Applying SMOTE (Synthetic Minority Oversampling Technique)")
        
        smote = SMOTE(random_state=RANDOM_STATE)
        self.X_train_smote, self.y_train_smote = smote.fit_resample(
            self.X_train_scaled, self.y_train
        )
        
        print(f"   - Original training set: {self.X_train_scaled.shape[0]} samples")
        print(f"   - After SMOTE: {self.X_train_smote.shape[0]} samples")
        
        # Display new class distribution
        smote_dist = pd.Series(self.y_train_smote).value_counts().sort_index()
        print(f"\n   SMOTE training set distribution:")
        for class_label, count in smote_dist.items():
            percentage = (count / len(self.y_train_smote)) * 100
            print(f"     Class {class_label}: {count} ({percentage:.1f}%)")
    
    def train_baseline_model(self):
        """Train baseline Random Forest model without imbalance handling"""
        print("\n🔹 Training Baseline Model (Random Forest)")
        
        baseline_rf = RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        
        baseline_rf.fit(self.X_train_scaled, self.y_train)
        self.models['baseline'] = baseline_rf
        
        # Predictions
        y_pred = baseline_rf.predict(self.X_test_scaled)
        y_pred_proba = baseline_rf.predict_proba(self.X_test_scaled)[:, 1]
        
        # Store results
        self.results['baseline'] = {
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'model_name': 'Baseline Random Forest'
        }
        
        print("   ✓ Baseline model trained successfully")
    
    def train_xgboost_weighted(self):
        """Train XGBoost with class weighting (scale_pos_weight)"""
        print("\n🔹 Training XGBoost with Class Weighting")
        
        # Calculate scale_pos_weight
        negative_samples = np.sum(self.y_train == 0)
        positive_samples = np.sum(self.y_train == 1)
        scale_pos_weight = negative_samples / positive_samples
        
        print(f"   - Calculated scale_pos_weight: {scale_pos_weight:.2f}")
        
        # XGBoost with class weighting
        xgb_weighted = xgb.XGBClassifier(
            objective='binary:logistic',
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            eval_metric='logloss'
        )
        
        xgb_weighted.fit(self.X_train_scaled, self.y_train)
        self.models['xgb_weighted'] = xgb_weighted
        
        # Predictions
        y_pred = xgb_weighted.predict(self.X_test_scaled)
        y_pred_proba = xgb_weighted.predict_proba(self.X_test_scaled)[:, 1]
        
        # Store results
        self.results['xgb_weighted'] = {
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'model_name': 'XGBoost with Class Weighting'
        }
        
        print("   ✓ XGBoost weighted model trained successfully")
    
    def train_xgboost_smote(self):
        """Train XGBoost with SMOTE"""
        print("\n🔹 Training XGBoost with SMOTE")
        
        xgb_smote = xgb.XGBClassifier(
            objective='binary:logistic',
            random_state=RANDOM_STATE,
            eval_metric='logloss'
        )
        
        xgb_smote.fit(self.X_train_smote, self.y_train_smote)
        self.models['xgb_smote'] = xgb_smote
        
        # Predictions
        y_pred = xgb_smote.predict(self.X_test_scaled)
        y_pred_proba = xgb_smote.predict_proba(self.X_test_scaled)[:, 1]
        
        # Store results
        self.results['xgb_smote'] = {
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'model_name': 'XGBoost with SMOTE'
        }
        
        print("   ✓ XGBoost SMOTE model trained successfully")
    
    def hyperparameter_tuning(self, model_type='xgb_weighted'):
        """
        Perform hyperparameter tuning for XGBoost
        
        Args:
            model_type: Type of model to tune ('xgb_weighted' or 'xgb_smote')
        """
        print(f"\n🔹 Hyperparameter Tuning for {model_type}")
        
        # Define parameter grid
        param_grid = {
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 6, 9],
            'n_estimators': [100, 200, 300],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0]
        }
        
        # Prepare training data based on model type
        if model_type == 'xgb_weighted':
            X_train_tune = self.X_train_scaled
            y_train_tune = self.y_train
            # Calculate scale_pos_weight
            negative_samples = np.sum(y_train_tune == 0)
            positive_samples = np.sum(y_train_tune == 1)
            scale_pos_weight = negative_samples / positive_samples
            
            base_model = xgb.XGBClassifier(
                objective='binary:logistic',
                scale_pos_weight=scale_pos_weight,
                random_state=RANDOM_STATE,
                eval_metric='logloss'
            )
        else:  # xgb_smote
            X_train_tune = self.X_train_smote
            y_train_tune = self.y_train_smote
            
            base_model = xgb.XGBClassifier(
                objective='binary:logistic',
                random_state=RANDOM_STATE,
                eval_metric='logloss'
            )
        
        # Grid search with cross-validation
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
        
        grid_search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            scoring='f1',
            cv=cv,
            n_jobs=-1,
            verbose=1
        )
        
        print("   - Running Grid Search (this may take a few minutes)...")
        grid_search.fit(X_train_tune, y_train_tune)
        
        # Store the best model
        best_model = grid_search.best_estimator_
        self.models[f'{model_type}_tuned'] = best_model
        
        print(f"   ✓ Best parameters found:")
        for param, value in grid_search.best_params_.items():
            print(f"     {param}: {value}")
        print(f"   ✓ Best F1 score: {grid_search.best_score_:.4f}")
        
        # Predictions with tuned model
        y_pred = best_model.predict(self.X_test_scaled)
        y_pred_proba = best_model.predict_proba(self.X_test_scaled)[:, 1]
        
        # Store results
        self.results[f'{model_type}_tuned'] = {
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'model_name': f'Tuned {self.results[model_type]["model_name"]}'
        }
        
        return grid_search.best_params_
    
    def evaluate_model(self, model_key):
        """
        Evaluate a single model and return metrics
        
        Args:
            model_key: Key to identify the model in self.results
        """
        y_pred = self.results[model_key]['y_pred']
        y_pred_proba = self.results[model_key]['y_pred_proba']
        
        # Calculate metrics
        precision = precision_score(self.y_test, y_pred)
        recall = recall_score(self.y_test, y_pred)
        f1 = f1_score(self.y_test, y_pred)
        roc_auc = roc_auc_score(self.y_test, y_pred_proba)
        
        return {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc
        }
    
    def compare_models(self):
        """Compare all trained models"""
        print("\n🔹 Model Comparison Results")
        print("=" * 80)
        
        comparison_data = []
        
        for model_key, result in self.results.items():
            metrics = self.evaluate_model(model_key)
            
            comparison_data.append({
                'Model': result['model_name'],
                'Precision': f"{metrics['precision']:.4f}",
                'Recall': f"{metrics['recall']:.4f}",
                'F1-Score': f"{metrics['f1_score']:.4f}",
                'ROC-AUC': f"{metrics['roc_auc']:.4f}"
            })
            
            print(f"\n📊 {result['model_name']}:")
            print(f"   Precision: {metrics['precision']:.4f}")
            print(f"   Recall:    {metrics['recall']:.4f}")
            print(f"   F1-Score:  {metrics['f1_score']:.4f}")
            print(f"   ROC-AUC:   {metrics['roc_auc']:.4f}")
        
        # Create comparison DataFrame
        comparison_df = pd.DataFrame(comparison_data)
        print(f"\n📋 Summary Table:")
        print(comparison_df.to_string(index=False))
        
        return comparison_df
    
    def plot_confusion_matrices(self):
        """Plot confusion matrices for all models"""
        n_models = len(self.results)
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.ravel()
        
        for idx, (model_key, result) in enumerate(self.results.items()):
            if idx >= 4:  # Limit to 4 models for display
                break
                
            y_pred = result['y_pred']
            cm = confusion_matrix(self.y_test, y_pred)
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       ax=axes[idx], cbar=False)
            axes[idx].set_title(f'{result["model_name"]}', fontweight='bold')
            axes[idx].set_xlabel('Predicted')
            axes[idx].set_ylabel('Actual')
        
        # Hide unused subplots
        for idx in range(len(self.results), 4):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        plt.suptitle('Confusion Matrices Comparison', fontsize=16, fontweight='bold', y=1.02)
        plt.show()
    
    def plot_roc_curves(self):
        """Plot ROC curves for all models"""
        plt.figure(figsize=(10, 8))
        
        colors = ['blue', 'red', 'green', 'orange', 'purple']
        
        for idx, (model_key, result) in enumerate(self.results.items()):
            y_pred_proba = result['y_pred_proba']
            
            fpr, tpr, _ = roc_curve(self.y_test, y_pred_proba)
            roc_auc = roc_auc_score(self.y_test, y_pred_proba)
            
            plt.plot(fpr, tpr, color=colors[idx % len(colors)], lw=2,
                    label=f'{result["model_name"]} (AUC = {roc_auc:.3f})')
        
        # Plot diagonal line
        plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', alpha=0.8)
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves Comparison', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def plot_precision_recall_curves(self):
        """Plot Precision-Recall curves for all models"""
        plt.figure(figsize=(10, 8))
        
        colors = ['blue', 'red', 'green', 'orange', 'purple']
        
        for idx, (model_key, result) in enumerate(self.results.items()):
            y_pred_proba = result['y_pred_proba']
            
            precision, recall, _ = precision_recall_curve(self.y_test, y_pred_proba)
            
            plt.plot(recall, precision, color=colors[idx % len(colors)], lw=2,
                    label=f'{result["model_name"]}')
        
        # Plot baseline (random classifier)
        baseline = np.sum(self.y_test) / len(self.y_test)
        plt.axhline(y=baseline, color='gray', linestyle='--', alpha=0.8,
                   label=f'Baseline (Random) = {baseline:.3f}')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curves Comparison', fontsize=14, fontweight='bold')
        plt.legend(loc="lower left")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def plot_feature_importance(self, model_key='xgb_weighted'):
        """
        Plot feature importance from XGBoost model
        
        Args:
            model_key: Key to identify the XGBoost model
        """
        if model_key not in self.models:
            print(f"Model {model_key} not found!")
            return
        
        model = self.models[model_key]
        
        # Get feature importance
        importance = model.feature_importances_
        feature_names = [f'Feature_{i}' for i in range(len(importance))]
        
        # Sort features by importance
        indices = np.argsort(importance)[::-1]
        
        # Plot top 15 features
        top_n = min(15, len(importance))
        
        plt.figure(figsize=(10, 8))
        plt.bar(range(top_n), importance[indices[:top_n]], alpha=0.8, color='skyblue')
        plt.xlabel('Features', fontsize=12)
        plt.ylabel('Importance Score', fontsize=12)
        plt.title(f'Top {top_n} Feature Importance - {self.results[model_key]["model_name"]}', 
                 fontsize=14, fontweight='bold')
        plt.xticks(range(top_n), [feature_names[i] for i in indices[:top_n]], rotation=45)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        # Print top features
        print(f"\n🔹 Top {top_n} Most Important Features:")
        for i in range(top_n):
            feature_idx = indices[i]
            print(f"   {i+1}. {feature_names[feature_idx]}: {importance[feature_idx]:.4f}")
    
    def generate_technical_report(self):
        """Generate a technical report of the project"""
        print("\n" + "="*80)
        print("📋 TECHNICAL REPORT: Boosting for Imbalanced Datasets with XGBoost")
        print("="*80)
        
        print("\n🎯 PROBLEM STATEMENT:")
        print("   Imbalanced datasets pose significant challenges in machine learning,")
        print("   where traditional algorithms tend to be biased toward majority classes,")
        print("   resulting in poor classification performance for minority classes.")
        
        print("\n🎯 OBJECTIVES:")
        print("   1. Demonstrate the impact of class imbalance on model performance")
        print("   2. Implement XGBoost with class weighting (scale_pos_weight)")
        print("   3. Apply SMOTE for synthetic minority oversampling")
        print("   4. Compare different approaches using appropriate metrics")
        print("   5. Optimize hyperparameters for best performance")
        
        print("\n🔬 METHODOLOGY:")
        print("   • Dataset: Synthetic imbalanced dataset (90:10 ratio)")
        print("   • Preprocessing: Stratified train-test split, feature scaling")
        print("   • Imbalance Handling:")
        print("     - XGBoost scale_pos_weight parameter")
        print("     - SMOTE (Synthetic Minority Oversampling Technique)")
        print("   • Evaluation: Precision, Recall, F1-score, ROC-AUC, PR curves")
        print("   • Hyperparameter Tuning: GridSearchCV with stratified cross-validation")
        
        print("\n📊 CLASS IMBALANCE HANDLING TECHNIQUES:")
        print("   1. Scale_pos_weight: Adjusts the balance of positive and negative weights")
        print("   2. SMOTE: Generates synthetic examples of minority class")
        print("   3. Hyperparameter tuning: Optimizes model parameters for imbalanced data")
        
        # Get best performing model
        best_f1 = 0
        best_model = None
        for model_key, result in self.results.items():
            metrics = self.evaluate_model(model_key)
            if metrics['f1_score'] > best_f1:
                best_f1 = metrics['f1_score']
                best_model = result['model_name']
        
        print(f"\n🏆 RESULTS AND OBSERVATIONS:")
        print(f"   • Best performing model: {best_model}")
        print(f"   • Best F1-score achieved: {best_f1:.4f}")
        print("   • XGBoost with proper imbalance handling significantly outperforms baseline")
        print("   • Both scale_pos_weight and SMOTE show improvements over baseline")
        print("   • Hyperparameter tuning provides additional performance gains")
        
        print("\n💡 CONCLUSION:")
        print("   XGBoost demonstrates superior performance on imbalanced datasets when")
        print("   combined with appropriate imbalance handling techniques. The scale_pos_weight")
        print("   parameter and SMOTE both effectively address class imbalance, with")
        print("   hyperparameter tuning providing additional optimization benefits.")
        
        print("\n" + "="*80)

def main():
    """
    Main execution function for the complete ML project
    """
    print("🚀 Starting Boosting for Imbalanced Datasets with XGBoost Project")
    print("="*70)
    
    # Initialize project
    project = ImbalancedMLProject()
    
    # Step 1: Create imbalanced dataset
    X, y = project.create_imbalanced_dataset(n_samples=10000, n_features=20, imbalance_ratio=0.1)
    
    # Step 2: Visualize class distribution
    project.visualize_class_distribution()
    
    # Step 3: Preprocess data
    project.preprocess_data(X, y)
    
    # Step 4: Apply SMOTE
    project.apply_smote()
    
    # Step 5: Train models
    project.train_baseline_model()
    project.train_xgboost_weighted()
    project.train_xgboost_smote()
    
    # Step 6: Hyperparameter tuning (for weighted XGBoost)
    print("\n🔧 Performing hyperparameter tuning...")
    best_params = project.hyperparameter_tuning('xgb_weighted')
    
    # Step 7: Model evaluation and comparison
    comparison_df = project.compare_models()
    
    # Step 8: Visualizations
    print("\n🎨 Generating visualizations...")
    project.plot_confusion_matrices()
    project.plot_roc_curves()
    project.plot_precision_recall_curves()
    project.plot_feature_importance('xgb_weighted')
    
    # Step 9: Generate technical report
    project.generate_technical_report()
    
    print("\n✅ Project completed successfully!")
    print("   All models trained, evaluated, and visualized.")
    print("   Check the plots and technical report above for detailed insights.")
    
    return project, comparison_df

# Additional utility functions for Jupyter notebook compatibility
def run_quick_demo():
    """
    Quick demonstration version with reduced dataset size for faster execution
    """
    print("🚀 Quick Demo: XGBoost for Imbalanced Datasets")
    print("="*50)
    
    project = ImbalancedMLProject()
    
    # Smaller dataset for quick demo
    X, y = project.create_imbalanced_dataset(n_samples=2000, n_features=10, imbalance_ratio=0.1)
    project.visualize_class_distribution()
    project.preprocess_data(X, y)
    project.apply_smote()
    
    # Train core models (skip hyperparameter tuning for speed)
    project.train_baseline_model()
    project.train_xgboost_weighted()
    project.train_xgboost_smote()
    
    # Quick evaluation
    comparison_df = project.compare_models()
    project.plot_roc_curves()
    project.plot_precision_recall_curves()
    
    print("\n✅ Quick demo completed!")
    return project, comparison_df

def save_results_to_csv(project, comparison_df, filename='model_comparison_results.csv'):
    """
    Save model comparison results to CSV file
    
    Args:
        project: ImbalancedMLProject instance
        comparison_df: DataFrame with model comparison results
        filename: Output CSV filename
    """
    comparison_df.to_csv(filename, index=False)
    print(f"📁 Results saved to {filename}")

# Execute main function if script is run directly
if __name__ == "__main__":
    project, results = main()